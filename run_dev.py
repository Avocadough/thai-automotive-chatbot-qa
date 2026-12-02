"""Generate development replies only. The answer key is never read."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_SHA = "7cd4618c1faf8b7233c6c906dac1694b6a47684b37b8895d470ac688520b9c01"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render(instruction, catalog, messages):
    first = instruction + "\nแค็ตตาล็อกสมมติ\n" + json.dumps(
        catalog, ensure_ascii=False, separators=(",", ":")
    ) + "\n\n"
    parts = []
    for index, message in enumerate(messages):
        role = {"user": "user", "assistant": "model"}[message["role"]]
        content = (first if index == 0 else "") + message["content"]
        parts.append(f"<start_of_turn>{role}\n{content}<end_of_turn>\n")
    return "".join(parts) + "<start_of_turn>model\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path.home() / ".ollama" / "models" / "blobs" / ("sha256-" + MODEL_SHA))
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    args = parser.parse_args()
    runner = args.runner.resolve(strict=True)
    model = args.model.resolve(strict=True)
    if digest(model) != MODEL_SHA:
        parser.error("Model digest differs from the frozen Gemma 3 1B weights")
    prompt = ROOT / "prompts/v1.txt"
    catalog = ROOT / "data/catalog.json"
    inputs = ROOT / "data/dev/inputs.json"
    cases = json.loads(inputs.read_text(encoding="utf-8"))
    instruction = prompt.read_text(encoding="utf-8").strip()
    products = json.loads(catalog.read_text(encoding="utf-8"))
    meta = {"model_sha256": MODEL_SHA, "runner_sha256": digest(runner),
            "prompt_sha256": digest(prompt), "catalog_sha256": digest(catalog),
            "dev_sha256": digest(inputs), "backend": "llama.cpp 5d01670 CPU",
            "sampling": "greedy", "threads": 4, "context": 4096, "max_new_tokens": 160}
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for case in cases:
            text = render(instruction, products, case["messages"])
            record = {"id": case["id"], "config": meta}
            try:
                result = subprocess.run([str(runner), str(model)], cwd=runner.parent,
                                        input=text.encode(), capture_output=True, timeout=180)
                result.check_returncode()
                record["reply"] = result.stdout.decode("utf-8")
            except subprocess.CalledProcessError as exc:
                record["error"] = f"runner exit {exc.returncode}"
                print(exc.stderr.decode(errors="replace")[-1000:], flush=True)
            except (subprocess.TimeoutExpired, UnicodeDecodeError, OSError) as exc:
                record["error"] = type(exc).__name__
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            print(case["id"], "error" if "error" in record else "generated", flush=True)


if __name__ == "__main__":
    main()
