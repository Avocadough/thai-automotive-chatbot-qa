import json
import unittest
from pathlib import Path

from fitment import decide
from vehicle_state import vehicle_evidence


class StockIntentTest(unittest.TestCase):
    catalog = json.loads((Path(__file__).parent / "data/catalog.json").read_text(encoding="utf-8"))

    def test_inventory_questions_and_personal_quantities(self):
        for text, action in [
            ("เห็นว่าเหลือ 3 ขวด ช่วยคอนเฟิร์มยอดให้หน่อย", "handoff"),
            ("ที่ร้านเหลือกี่ขวดครับ", "handoff"),
            ("ผมมีอยู่ 3 ขวด ใช้กับรถรุ่นนี้ได้ไหม", "clarify"),
            ("ริว่า S ปี 2021 เครื่อง 1.5 ผมเหลือ 3 ขวด ใช้รหัสไหน", "recommend"),
        ]:
            with self.subTest(text=text):
                messages = [{"role": "user", "content": text}]
                match, _ = vehicle_evidence(messages, self.catalog)
                decision = decide(messages, self.catalog, match=match)
                self.assertEqual(decision["action"], action)
                self.assertEqual(decision.get("commercial", []), ["สต๊อก"] if action == "handoff" else [])
