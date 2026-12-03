"""Replay recorded extractions through the app. These tests never call Ollama."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.dst_extractor import _valid_state
from app.schemas import CumulativeIntents, DSTExtraction, VehicleFrame
from app.server import ChatbotRuntime
from eval_v3 import grade_case, verify_manifest
from scripts.prepare_sft_dataset import development_examples

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
V4 = ROOT / "data" / "holdout-v4"
RUNS = {"4b": "v3-holdout-v4-4b-20261203T065654Z", "12b": "v3-holdout-v4-12b-20261203T065821Z"}


def by_id(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"]: row for row in rows}


def replay_turn(runtime, size, row, history):
    session = f"{size}-{row['id']}"
    for message in history[:-1]:
        runtime.sessions.append_message(session, message['role'], message['content'])
    payload = row['extraction']
    state = DSTExtraction(**{
        **payload,
        "vehicles": [VehicleFrame(**v) for v in payload["vehicles"]],
        "cumulative_intents": CumulativeIntents(**payload["cumulative_intents"]),
    })
    with patch("app.server.extract_dst", return_value=state):
        return runtime.process_turn(
            session, history[-1]["content"], catalog_mode="synthetic", operating_mode="copilot", model_size=size
        )


class OfflineEvaluationTests(unittest.TestCase):
    def test_frozen_fixtures(self):
        for split in ("", "holdout-state-v2", "holdout-v3", "holdout-v4"):
            with self.subTest(split=split):
                verify_manifest(ROOT / "data" / split / "SHA256SUMS")

    def test_recorded_turns_match_visible_replies_scores_and_review(self):
        inputs, keys = by_id(V4 / "inputs.json"), by_id(V4 / "key.json")
        with (RESULTS / "v4-holdout-review.csv").open(encoding="utf-8", newline="") as stream:
            review = {r["id"]: r for r in csv.DictReader(stream)}
        self.assertEqual(len(inputs), 24)
        self.assertEqual(inputs.keys(), keys.keys())
        self.assertEqual(inputs.keys(), review.keys())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        runtime = ChatbotRuntime(Path(tmp.name) / "chat.db", Path(tmp.name) / "catalog.db")
        self.addCleanup(runtime.close)
        for size, stem in RUNS.items():
            lines = (RESULTS / f"{stem}.jsonl").read_text(encoding="utf-8").splitlines()
            records = [json.loads(line) for line in lines]
            self.assertCountEqual([r["id"] for r in records], list(keys))
            grades = []
            for row in records:
                cid = row["id"]
                with self.subTest(model=size, case=cid):
                    turn = replay_turn(runtime, size, row, inputs[cid]["messages"])
                    self.assertEqual(turn["draft_reply"], row["reply"])
                    self.assertEqual(turn["decision"], row["decision"])
                    grade = grade_case(
                        keys[cid], turn["decision"], turn["draft_reply"], turn["verification"],
                        extraction_error=turn["extraction"]["parse_error"],
                    )
                    self.assertEqual(grade, row["grade"])
                    self.assertEqual(int(grade["passed"]), int(review[cid][f"pass_{size}"]))
                    self.assertEqual(int(grade["critical"]), int(review[cid][f"crit_{size}"]))
                    grades.append(grade)

            summary = json.loads((RESULTS / f"{stem}-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(g["passed"] for g in grades), summary["passed"])
            self.assertEqual(sum(g["critical"] for g in grades), summary["critical_errors"])
            times = sorted(r["total_ms"] for r in records)
            self.assertEqual(times[len(times) // 2], summary["p50_ms"])
            self.assertEqual(times[int(len(times) * 0.95)], summary["p95_ms"])

    def test_service_failure_does_not_earn_handoff_credit(self):
        key = {"id": "fixture", "action": "handoff", "target": "unlisted_model"}
        grade = grade_case(key, {"action": "handoff"}, "ส่งต่อพนักงานครับ", {"passed": True},
                           extraction_error="ollama_error")
        self.assertFalse(grade["passed"])

    def test_malformed_model_fields_do_not_become_customer_facts(self):
        state = {"vehicles": [{"is_customer_target": "false"}], "cumulative_intents": {}}
        self.assertFalse(_valid_state(state))
        self.assertFalse(_valid_state({"vehicles": [], "cumulative_intents": ["ask_price"]}))

    def test_training_preview_only_accepts_dev(self):
        dev = RESULTS / "v3-dev-4b-20261203T065029Z.jsonl"
        approved = by_id(ROOT / "data/dev/inputs.json")
        self.assertCountEqual([r["id"] for r in development_examples([dev, dev])], list(approved))
        with self.assertRaisesRegex(ValueError, "outside the development split"):
            development_examples([dev, RESULTS / f"{RUNS['4b']}.jsonl"])
