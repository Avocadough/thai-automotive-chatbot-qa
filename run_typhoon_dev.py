"""Run a selected prompt on the frozen development conversations with Typhoon."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

from run_dev import ROOT, digest
from fitment import decide, retrieve_catalog, handoff_reply

MODEL = "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M"
WEIGHTS_SHA = "b365302922688f3a3c9ac8e3c00ab97a152cac0cdbf4eb5a734ecb483ae3e511"
OPTIONS = {"temperature": 0, "seed": 17, "num_ctx": 4096, "num_predict": 160,
           "stop": ["<|im_end|>", "<|im_start|>"]}
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(path, body=None):
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/" + path, data=payload,
                                 headers={"Content-Type": "application/json"})
    with LOCAL.open(req, timeout=240) as response:
        return json.load(response)


def messages_for(case, instruction, catalog):
    context = instruction + "\nแค็ตตาล็อกสมมติ\n" + json.dumps(
        catalog, ensure_ascii=False, separators=(",", ":")
    ) + "\n\n"
    messages = [dict(message) for message in case["messages"]]
    messages[0]["content"] = context + messages[0]["content"]
    return messages


def raw_prompt(messages, gemma=False):
    # Text-only, no-tools branch of typhoon-ai/typhoon2.5-qwen3-4b/chat_template.jinja.
    parts = []
    for message in messages:
        role = message["role"]
        if role not in ("user", "assistant"):
            raise ValueError(f"Unexpected role in dev conversation: {role}")
        if gemma:
            speaker = "model" if role == "assistant" else "user"
            parts.append(f"<start_of_turn>{speaker}\n{message['content']}<end_of_turn>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{message['content']}<|im_end|>\n")
    if gemma:
        return "".join(parts) + "<start_of_turn>model\n"
    return "".join(parts) + "<|im_start|>assistant\n"


def drafting_guidance(decision, retrieval):
    labels = {"model": "รุ่นรถ", "year": "ปีรุ่นรถ", "engine_l": "ขนาดเครื่องยนต์ (ลิตร)"}
    facts = " ".join(f"{labels[k]} {v}" for k, v in retrieval["fields"].items())
    if decision["action"] == "recommend":
        return (f"ลูกค้ายืนยันแล้ว: {facts}\n"
                f"ตอบสั้น ๆ โดยระบุรุ่น ปี เครื่อง และรหัสสินค้า {decision['sku']} ในประโยคเดียว")
    return (f"ลูกค้ายืนยันแล้ว: {facts or 'ยังไม่มีรายละเอียดครบช่อง'}\n"
            f"ถามลูกค้าเพียงคำถามเดียวเรื่อง{labels[decision['field']]} "
            "ไม่ถามข้อมูลที่ทราบแล้ว และรอยืนยันก่อนแนะนำสินค้า")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2", "v3", "rag", "rag-handoff", "rag-guided"), default="v1", help="Pipeline to evaluate")
    parser.add_argument("--pull", action="store_true", help="Download the official GGUF with Ollama")
    parser.add_argument("--model-size", choices=("4b", "12b"), default="4b")
    parser.add_argument("--final-pair", action="store_true", help="Run the frozen 4B RAG control and guided candidate on the final split")
    args = parser.parse_args()
    if args.final_pair:
        if args.model_size != "4b" or args.version != "v1":
            parser.error("--final-pair selects the model and both versions automatically")
        for line in (ROOT / "data/SHA256SUMS").read_text().splitlines():
            expected, name = line.split()
            if digest(ROOT / name) != expected:
                raise ValueError(f"Frozen fixture changed: {name}")
        for version in ("rag", "rag-guided"):
            run(version, "final", "4b", args.pull and version == "rag")
    else:
        run(args.version, "dev", args.model_size, args.pull)


def run(version, split, model_size, pull):
    gemma = model_size == "12b"
    model = "scb10x/typhoon2.1-gemma3-12b:latest" if gemma else MODEL
    options = {**OPTIONS, "stop": ["<end_of_turn>"]} if gemma else OPTIONS
    if pull:
        subprocess.run(["ollama", "pull", model], check=True)
    details = api("show", {"model": model})
    expected = r"0ede40ccda0f[0-9a-f]{52}" if gemma else WEIGHTS_SHA
    weights = re.search(expected, details.get("modelfile", ""))
    if not weights:
        raise ValueError("The installed model does not reference the expected official weights")
    use_handoff = version in ("rag-handoff", "rag-guided")
    use_rag = version == "rag" or use_handoff
    prompt_version = "v2" if use_rag else version
    paths = [ROOT / p for p in (f"prompts/{prompt_version}.txt", "data/catalog.json", f"data/{split}/inputs.json")]
    prompt, catalog, inputs = paths
    settings = {"model": model, "model_sha256": weights.group(), "options": options,
                "ollama": api("version")["version"], "format": "Gemma turns, raw generate" if gemma else "Typhoon ChatML, raw generate",
                "prompt_sha256": digest(prompt), "catalog_sha256": digest(catalog), f"{split}_sha256": digest(inputs)}
    instruction = prompt.read_text(encoding="utf-8").strip()
    if version == "v3" or use_rag:
        settings["fitment_sha256"] = digest(ROOT / "fitment.py")
    products = json.loads(catalog.read_text(encoding="utf-8"))
    cases = json.loads(inputs.read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "typhoon-12b" if gemma else "typhoon"
    output = ROOT / "results" / f"{prefix}-{split}-{version}-{stamp}.jsonl"
    print(output, flush=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            decision = None
            retrieval = None
            if version == "v3":
                decision = decide(case["messages"], products)
                content = instruction + "\n" + json.dumps(decision, ensure_ascii=False)
                rendered = raw_prompt([{"role": "user", "content": content}], gemma)
            else:
                context = products
                if use_rag:
                    context, retrieval = retrieve_catalog(case["messages"], products)
                if use_handoff:
                    decision = decide(case["messages"], products)
                    reply = handoff_reply(decision)
                    if reply is not None:
                        row = {"id": case["id"], "config": settings, "retrieval": retrieval,
                               "decision": decision, "source": "rule", "reply": reply}
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        print(case["id"], "rule", flush=True)
                        continue
                case_instruction = instruction
                if version == "rag-guided":
                    case_instruction += "\n" + drafting_guidance(decision, retrieval)
                rendered = raw_prompt(messages_for(case, case_instruction, context), gemma)
            body = {"model": model, "stream": False, "options": options,
                    "raw": True, "prompt": rendered}
            row = {"id": case["id"], "config": settings,
                   "input_sha256": hashlib.sha256(rendered.encode()).hexdigest()}
            if decision is not None:
                row["decision"] = decision
            if use_handoff:
                row["source"] = "model"
            if retrieval is not None:
                row["retrieval"] = retrieval
            started = time.perf_counter()
            try:
                result = api("generate", body)
                row["reply"] = result["response"]
                row["done_reason"] = result.get("done_reason")
                row["load_ms"] = result.get("load_duration", 0) / 1e6
            except (OSError, ValueError, KeyError) as exc:
                row["error"] = str(exc)
            row["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
            try:
                loaded = api("ps")["models"]
                row["resident_vram_bytes"] = next((m.get("size_vram") for m in loaded
                                                     if model.lower() == m["name"].lower()), None)
            except (OSError, ValueError, KeyError):
                row["resident_vram_bytes"] = None
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(case["id"], "error" if "error" in row else "generated", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Typhoon preflight failed: {exc}")
