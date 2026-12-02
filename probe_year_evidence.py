"""Compare model-year extraction on diagnostic Thai minimal pairs, without calling a model."""
import csv
import json
import re
from pathlib import Path

from fitment import match_vehicle

ROOT = Path(__file__).resolve().parent
YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d)")
CUES = {
    "model": re.compile(r"(?:ปีรุ่น(?:รถ)?|โมเดลปี)\s*$"),
    "registration": re.compile(r"(?:ปีจดทะเบียน|จดทะเบียน(?:ปี)?)\s*$"),
    "purchase": re.compile(r"(?:ซื้อ(?:เมื่อ)?ปี)\s*$"),
}


def year_evidence(text):
    mentions = []
    for match in YEAR.finditer(text):
        before = text[:match.start()]
        kind = next((name for name, cue in CUES.items() if cue.search(before)), "unspecified")
        mentions.append({"value": match.group(), "kind": kind, "span": match.span()})
    return mentions


def main():
    catalog = json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))
    with (ROOT / "research/year-pairs.csv").open(encoding="utf-8", newline="") as stream:
        cases = list(csv.DictReader(stream))
    old_hits = new_hits = 0
    for case in cases:
        text = case["utterance"]
        facts, _, _, _ = match_vehicle([{"role": "user", "content": text}], catalog)
        baseline = str(facts.get("year", ""))
        mentions = year_evidence(text)
        years = {m["value"] for m in mentions if m["kind"] == "model"}
        candidate = next(iter(years)) if len(years) == 1 else ""
        expected = case["expected_model_year"]
        old_hits += baseline == expected
        new_hits += candidate == expected
        print(case["pair"], case["case"], "expected", expected or "-",
              "baseline", baseline or "-", "candidate", candidate or "-", "evidence", mentions)
    print(f"Exact model-year matches: baseline {old_hits}/{len(cases)}, candidate {new_hits}/{len(cases)}")


if __name__ == "__main__":
    main()
