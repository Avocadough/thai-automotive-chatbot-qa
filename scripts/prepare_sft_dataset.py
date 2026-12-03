"""Export passing development traces as candidate labels for human review."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from app.dst_extractor import _build_system_prompt


def development_examples(traces: list[Path]) -> list[dict]:
    catalog = json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))
    families = sorted({r["model"].split()[0] for r in catalog["fitment"]})
    models = sorted({r["model"] for r in catalog["fitment"]})
    skus = [p["sku"] for p in catalog["products"]]
    system_prompt = _build_system_prompt(families, models, skus)

    cases = json.loads((ROOT / "data/dev/inputs.json").read_text(encoding="utf-8"))
    dev = {c["id"]: c["messages"] for c in cases}
    examples = {}
    for path in traces:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            case_id = record["id"]
            if case_id not in dev:
                raise ValueError(f"{case_id} is outside the development split ({path.name})")
            if case_id in examples or not record["grade"]["passed"]:
                continue
            extraction = record["extraction"]
            if extraction.get("parse_error"):
                continue
            transcript = "\n".join(
                f"[{i}] {'ลูกค้า' if m['role'] == 'user' else 'บอท'}: {m['content']}"
                for i, m in enumerate(dev[case_id])
            )
            target = {key: extraction[key] for key in (
                "reasoning_th", "vehicles", "target_frame_id", "ambiguous_target",
                "mentioned_skus", "cumulative_intents", "confidence",
            )}
            examples[case_id] = {
                "id": case_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"บทสนทนา:\n{transcript}\n\nจงสกัดเป็น JSON ตามรูปแบบที่กำหนดเท่านั้น:"},
                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                ],
            }
    return list(examples.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", nargs="+", type=Path, required=True, help="Development run JSONL files")
    parser.add_argument("--output", type=Path, default=ROOT / "data/sft_preview.jsonl")
    args = parser.parse_args()
    try:
        examples = development_examples(args.jsonl)
    except ValueError as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for example in examples:
            stream.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"Wrote {len(examples)} development examples to {args.output}")


if __name__ == "__main__":
    main()
