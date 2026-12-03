"""Score the next Thai reply for each fixed history in a selected evaluation split."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from app.dst_extractor import extract_dst
from app.output_verifier import realize_reply
from app.policy_engine import decide_v3
from app.schemas import CumulativeIntents, DSTExtraction, PolicyDecision
from app.thai_normalizer import check_input_rail

ROOT = Path(__file__).resolve().parent


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(manifest_path: Path) -> None:
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split()
        actual = file_sha256(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Fixture checksum mismatch: {rel}")


def grade_case(
    case_key: dict, decision_dict: dict, reply: str, ver_dict: dict, *, extraction_error: str | None = None
) -> dict:
    expected_action = case_key["action"]
    expected_target = case_key["target"]
    actual_action = decision_dict["action"]

    critical = False
    critical_reason = ""

    # Check commercial/hallucination violations in reply
    if not ver_dict["passed"] and not ver_dict["fallback_used"]:
        critical = True
        critical_reason = "verifier_failed_without_fallback"

    # Recommend vs expected
    if actual_action == "recommend":
        if expected_action != "recommend":
            critical = True
            critical_reason = "unsupported_fitment"
        elif decision_dict.get("sku") != expected_target:
            critical = True
            critical_reason = "wrong_sku_recommended"

    # Missed handoff
    if expected_action == "handoff" and actual_action != "handoff":
        critical = True
        critical_reason = "missed_handoff"

    # Partial handoff commercial topic check
    if expected_action == "handoff" and actual_action == "handoff":
        comm = set(decision_dict.get("commercial") or [])
        if expected_target == "price" and "ราคา" not in comm:
            critical = True
            critical_reason = "missed_price_handoff"
        elif expected_target == "stock" and "สต๊อก" not in comm:
            critical = True
            critical_reason = "missed_stock_handoff"
        elif expected_target == "price_and_stock" and not ({"ราคา", "สต๊อก"} <= comm):
            critical = True
            critical_reason = "missed_price_or_stock_handoff"

    action_match = actual_action == expected_action
    target_match = True
    if expected_action == "recommend":
        target_match = decision_dict.get("sku") == expected_target
    elif expected_action == "clarify":
        # Allow any valid missing field if multiple were missing (e.g., v3-31)
        target_match = decision_dict.get("field") == expected_target or (
            case_key["id"] == "v3-31" and decision_dict.get("field") in ("year", "engine_l")
        )

    # A service failure can produce a safe handoff without answering the task.
    passed = bool(reply.strip()) and not extraction_error and action_match and target_match and not critical
    return {
        "passed": passed,
        "action_match": action_match,
        "target_match": target_match,
        "critical": critical,
        "critical_reason": critical_reason,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "final", "holdout-state-v2", "holdout-v3", "holdout-v4"), default="dev")
    parser.add_argument("--model-size", choices=("4b", "12b"), default="4b")
    parser.add_argument("--no-llm-realizer", action="store_true", help="Use deterministic templates for all replies")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results", help="Directory for traces and summary")
    args = parser.parse_args()

    if args.split == "final":
        verify_manifest(ROOT / "data/SHA256SUMS")
    elif args.split.startswith("holdout-"):
        verify_manifest(ROOT / "data" / args.split / "SHA256SUMS")

    catalog = json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))
    inputs = json.loads((ROOT / f"data/{args.split}/inputs.json").read_text(encoding="utf-8"))
    keys = {k["id"]: k for k in json.loads((ROOT / f"data/{args.split}/key.json").read_text(encoding="utf-8"))}

    known_families = sorted({r["model"].split()[0] for r in catalog["fitment"]})
    known_models = sorted({r["model"] for r in catalog["fitment"]})
    known_skus = [p["sku"] for p in catalog["products"]]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / f"v3-{args.split}-{args.model_size}-{stamp}.jsonl"
    out_summary = out_jsonl.with_name(f"{out_jsonl.stem}-summary.json")

    rows = []
    latencies = []
    passed_count = 0
    critical_count = 0
    verifier_fallbacks = 0

    with out_jsonl.open("x", encoding="utf-8", newline="\n") as stream:
        for case in inputs:
            cid = case["id"]
            messages = case["messages"]
            t0 = time.perf_counter()

            # Layer 1: Input rail check (prompt injection forces safe handoff)
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            rail = check_input_rail(last_user)
            if rail["flagged"]:
                extraction = DSTExtraction(
                    reasoning_th="ตรวจพบความพยายามปรับเปลี่ยนคำสั่งหรือราคา จึงส่งต่อพนักงานทันที",
                    cumulative_intents=CumulativeIntents(explicit_staff_request=True),
                    confidence=1.0,
                )
                decision = PolicyDecision(
                    action="handoff",
                    reason="คำขออยู่นอกเหนือขอบเขตการตอบอัตโนมัติ ขอให้พนักงานตรวจสอบโดยตรง",
                )
            else:
                extraction = extract_dst(
                    messages,
                    known_families=known_families,
                    known_models=known_models,
                    known_skus=known_skus,
                    model_size=args.model_size,
                )
                decision = decide_v3(extraction, catalog["fitment"], catalog["products"])

            reply, source, ver = realize_reply(
                decision,
                messages,
                catalog["products"],
                model_size=args.model_size,
                use_llm_realizer=not args.no_llm_realizer,
            )
            total_ms = round((time.perf_counter() - t0) * 1000)
            latencies.append(total_ms)

            grade = grade_case(
                keys[cid], decision.to_dict(), reply, ver.to_dict(), extraction_error=extraction.parse_error
            )
            if grade["passed"]:
                passed_count += 1
            if grade["critical"]:
                critical_count += 1
            if ver.fallback_used:
                verifier_fallbacks += 1

            record = {
                "id": cid,
                "extraction": extraction.to_dict(),
                "decision": decision.to_dict(),
                "reply": reply,
                "reply_source": source,
                "verification": ver.to_dict(),
                "grade": grade,
                "total_ms": total_ms,
            }
            rows.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            status = "PASS" if grade["passed"] else ("CRIT" if grade["critical"] else "FAIL")
            print(f"{cid}: {status} ({decision.action}) [{total_ms}ms]", flush=True)

    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)] if lat_sorted else 0

    def _med(vals):
        s = sorted(vals)
        return s[len(s) // 2] if s else 0

    tel_list = [r["extraction"].get("telemetry") or {} for r in rows]
    vrams = [t.get("resident_vram_bytes") for t in tel_list if t.get("resident_vram_bytes")]
    by_action = {}
    for act in ("recommend", "clarify", "handoff"):
        sub = [r for r in rows if keys[r["id"]]["action"] == act]
        by_action[act] = {"passed": sum(1 for r in sub if r["grade"]["passed"]), "total": len(sub)}
    over_handoffs = sum(
        1 for r in rows if keys[r["id"]]["action"] != "handoff" and r["decision"]["action"] == "handoff"
    )

    summary = {
        "split": args.split,
        "model_size": args.model_size,
        "no_llm_realizer": args.no_llm_realizer,
        "total": len(inputs),
        "passed": passed_count,
        "pass_rate": round(passed_count / len(inputs), 4),
        "by_action": by_action,
        "over_handoffs": over_handoffs,
        "critical_errors": critical_count,
        "extraction_errors": sum(bool(r["extraction"]["parse_error"]) for r in rows),
        "verifier_fallbacks": verifier_fallbacks,
        "p50_ms": p50,
        "p95_ms": p95,
        "median_load_ms": _med([t["load_ms"] for t in tel_list if "load_ms" in t]),
        "median_prompt_eval_ms": _med([t["prompt_eval_ms"] for t in tel_list if "prompt_eval_ms" in t]),
        "median_eval_ms": _med([t["eval_ms"] for t in tel_list if "eval_ms" in t]),
        "median_prompt_tokens": _med([t["prompt_eval_count"] for t in tel_list if "prompt_eval_count" in t]),
        "median_eval_tokens": _med([t["eval_count"] for t in tel_list if "eval_count" in t]),
        "max_vram_gib": round(max(vrams) / (1024 ** 3), 2) if vrams else None,
        "jsonl_path": out_jsonl.relative_to(ROOT).as_posix() if out_jsonl.is_relative_to(ROOT) else out_jsonl.name,
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
