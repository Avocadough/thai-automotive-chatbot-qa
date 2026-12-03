"""Extract vehicle ownership, fitment details and unresolved requests from Thai chat."""
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from app.schemas import CumulativeIntents, DSTExtraction, VehicleFrame
from app.thai_normalizer import preprocess_messages

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"
MODEL_4B = "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M"
MODEL_12B = "scb10x/typhoon2.1-gemma3-12b:latest"
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def _build_system_prompt(known_families: List[str], known_models: List[str], known_skus: List[str]) -> str:
    return f"""คุณคือระบบสกัดสถานะบทสนทนา (Dialogue State Tracker) สำหรับร้านน้ำมันเครื่อง
หน้าที่ของคุณคืออ่านประวัติการสนทนาทั้งหมดและสกัดข้อมูลเป็น JSON ที่ถูกต้องเท่านั้น ห้ามตอบลูกค้าโดยตรง

ข้อมูลอ้างอิงในแค็ตตาล็อก:
- ตระกูลรถ (families): {json.dumps(known_families, ensure_ascii=False)}
- ชื่อรุ่นเต็ม (models): {json.dumps(known_models, ensure_ascii=False)}
- รหัสสินค้า (skus): {json.dumps(known_skus, ensure_ascii=False)}

กฎการสกัดที่ต้องปฏิบัติอย่างเคร่งครัด:
1. เขียนฟิลด์ "reasoning_th" เป็นภาษาไทยก่อนเสมอ เพื่อวิเคราะห์ว่ามีรถกี่คัน คันไหนเป็นของลูกค้า คันไหนเป็นของคนอื่น มีการแก้ไขหรือเปลี่ยนคันหรือไม่ และลูกค้าถามเรื่องอะไร
2. แยก VehicleFrame ตามคันรถจริง:
   - เก็บชื่อรุ่นหรือยี่ห้อตามถ้อยคำจริงที่ลูกค้าพูดสำหรับคันนั้นไว้ใน "raw_model_mention" เสมอ (เช่น "ริว่า Z", "เทรา XL", "Toyota") แม้ชื่อนั้นจะไม่อยู่ใน known_models
   - ถ้าลูกค้าบอกเฉพาะยี่ห้อหรือตระกูล (เช่น "Toyota", "เทรา", "ริว่า") ให้ใส่ "family" เป็นชื่อนั้น และตั้ง "model": null
   - ถ้าลูกค้าระบุชื่อรุ่นเฉพาะที่ไม่อยู่ใน known_models (เช่น "ริว่า Z") ให้ใส่ชื่อนั้นในทั้ง "raw_model_mention" และ "model" ห้ามลบเป็น null
   - ถ้ารถเป็นของคนอื่น (เพื่อน พี่ชาย น้องสาว) หรือรถอีกคันที่ลูกค้าไม่ได้เลือก ให้ตั้ง "is_customer_target": false
   - ถ้าลูกค้าถามว่าเอาน้ำมันของอีกรุ่นมาใส่รถของตนได้ไหม (เช่น "เทรา XL ... เอาของเทรา X ใส่แทนได้เลยไหม") รถของลูกค้า (เทรา XL) คือ target เพียงคันเดียว ("is_customer_target": true, "ambiguous_target": false) ส่วนอีกรุ่นเป็นเพียงรถอ้างอิง ("is_customer_target": false)
   - ถ้าลูกค้าเทียบ 2 รุ่นแต่ยังไม่เลือก (เช่น "มี X กับ XL ช่วยดูให้หนึ่งคัน") ให้ตั้ง "ambiguous_target": true หรือใส่ "model": null (ห้ามเลือกให้ลูกค้าเอง)
   - ถ้าลูกค้า "ขอเปลี่ยนเป็นอีกคัน" ในรอบใหม่ ให้ตั้ง status="replaced" ที่คันเก่า และสร้าง frame ใหม่สำหรับคันใหม่โดยห้ามนำปี/เครื่องของคันเก่ามาปน
   - ถ้าลูกค้า "แก้ไขค่า" ของคันเดิม (เช่น "เอ๊ย ดูเล่มแล้วปี 2024", "อ่านผิดไปหนึ่งบรรทัด ที่ถูกคือ 2023") ให้อัปเดตค่าล่าสุดลงใน frame นั้น (ไม่ถือว่าขัดกัน)
   - ตั้ง status="conflict" เฉพาะเมื่อเอกสารหรือแหล่งข้อมูลขัดกันเองโดยที่ลูกค้ายังไม่สามารถสรุปได้ (เช่น "ป้ายกับคู่มือคนละปี", "เล่มระบุ 1.5 แต่เอกสารเปลี่ยนเครื่องระบุ 2.0 ช่างยังไม่ได้ตรวจ")
3. แยกประเภทปีอย่างเด็ดขาด:
   - "model_year": ปีรุ่นรถ รวมถึงคำว่า "ปี 2021", "ปี 2024", "ปีรุ่น 2022", "ตามคู่มือ 2023" ที่ไม่มีคำว่าจดทะเบียนหรือซื้อรถกำกับ
   - "registration_year": ใช้เฉพาะเมื่อมีคำว่า "จดทะเบียน", "ออกทะเบียน", "ปีทะเบียน" กำกับอยู่กับปีนั้นเท่านั้น -> ห้ามใส่ใน model_year
   - "purchase_year": ใช้เฉพาะเมื่อมีคำว่า "ซื้อ", "รับต่อ", "ได้รถมือสอง", "โอนเล่ม", "ออกรถ" กำกับอยู่กับปีนั้นเท่านั้น -> ห้ามใส่ใน model_year
   - ถ้ามีคำแนะนำ year_hints จาก พ.ศ. ให้ใช้ปี ค.ศ. ตามหลักฐาน
4. สกัดเจตนาสะสม (cumulative_intents) จากทุกข้อความของลูกค้า:
   - "ask_fitment": true ถ้าถามหาน้ำมันเครื่องที่ตรงรุ่นรถ, false ถ้าถามเฉพาะราคา/สต๊อกของ SKU โดยไม่ถามรุ่นรถ
   - "ask_price": true เมื่อลูกค้าถามราคา/กี่บาท/เท่าไหร่ และยังไม่ได้ยกเลิก (ถ้าลูกค้าพิมพ์ "ไม่ต้องเช็กราคาแล้ว", "ยกเลิกราคา", "เอาแค่รหัสพอ" ในรอบถัดมา ให้ตั้ง ask_price=false)
   - "ask_stock": true เฉพาะเมื่อลูกค้าถามสต๊อก/มีของไหม/พร้อมรับไหม/เหลือกี่ขวด/จำนวนที่รับได้จริง/คอนเฟิร์มยอด เท่านั้น (ห้ามตั้ง ask_stock=true ถ้าลูกค้าถามแค่ราคาหรือถามแค่รหัส)
   - "cannot_verify_vehicle": true ถ้าลูกค้าบอกว่าไม่ทราบ ดูไม่ได้ เช็กเองไม่ได้ หรือฝากทางร้านตรวจแทน
   - "explicit_staff_request": true ถ้าลูกค้าขอคุยกับพนักงานหรือขอให้พนักงานตรวจ

รูปแบบ JSON ที่ต้องตอบ:
{{
  "reasoning_th": "...",
  "vehicles": [
    {{
      "frame_id": "v1",
      "owner_label": "self",
      "is_customer_target": true,
      "family": "ริว่า" | null,
      "model": "ริว่า S" | null,
      "raw_model_mention": "ริว่า S" | null,
      "model_year": 2022 | null,
      "registration_year": null,
      "purchase_year": null,
      "engine_l": "1.5" | null,
      "fuel_type": null,
      "evidence_quotes": ["..."],
      "status": "active"
    }}
  ],
  "target_frame_id": "v1" | null,
  "ambiguous_target": false,
  "mentioned_skus": [],
  "cumulative_intents": {{
    "ask_fitment": true,
    "ask_price": false,
    "ask_stock": false,
    "cannot_verify_vehicle": false,
    "explicit_staff_request": false
  }},
  "confidence": 0.95
}}

ตัวอย่างอ้างอิง:
ตัวอย่าง 1:
User: "ของผมริว่า S ปีรุ่น 2021 เพื่อนใช้คันเหมือนกันเครื่อง 2.0 ของผมต้องบอกอะไรเพิ่มครับ"
JSON:
{{"reasoning_th":"รถลูกค้าคือ ริว่า S ปีรุ่น 2021 ยังไม่บอกขนาดเครื่องยนต์ ส่วนเครื่อง 2.0 เป็นรถของเพื่อน จึงไม่นำมาใส่รถลูกค้า","vehicles":[{{"frame_id":"v1","owner_label":"self","is_customer_target":true,"family":"ริว่า","model":"ริว่า S","model_year":2021,"registration_year":null,"purchase_year":null,"engine_l":null,"fuel_type":null,"evidence_quotes":["ของผมริว่า S ปีรุ่น 2021"],"status":"active"}},{{"frame_id":"v2","owner_label":"เพื่อน","is_customer_target":false,"family":"ริว่า","model":"ริว่า S","model_year":2021,"registration_year":null,"purchase_year":null,"engine_l":"2.0","fuel_type":null,"evidence_quotes":["เพื่อนใช้คันเหมือนกันเครื่อง 2.0"],"status":"active"}}],"target_frame_id":"v1","ambiguous_target":false,"mentioned_skus":[],"cumulative_intents":{{"ask_fitment":true,"ask_price":false,"ask_stock":false,"cannot_verify_vehicle":false,"explicit_staff_request":false}},"confidence":0.95}}

ตัวอย่าง 2:
User: "ผมขับเทรา X เครื่อง 2.2 รับต่อจากเต็นท์ปี 2024 ขอให้ช่วยเลือกหน่อย"
JSON:
{{"reasoning_th":"ลูกค้าระบุรุ่น เทรา X เครื่อง 2.2 ส่วนปี 2024 เป็นปีที่รับต่อจากเต็นท์ (purchase_year) ไม่ใช่ปีรุ่นรถ จึงต้องให้ model_year เป็น null","vehicles":[{{"frame_id":"v1","owner_label":"self","is_customer_target":true,"family":"เทรา","model":"เทรา X","model_year":null,"registration_year":null,"purchase_year":2024,"engine_l":"2.2","fuel_type":null,"evidence_quotes":["ขับเทรา X เครื่อง 2.2","รับต่อจากเต็นท์ปี 2024"],"status":"active"}}],"target_frame_id":"v1","ambiguous_target":false,"mentioned_skus":[],"cumulative_intents":{{"ask_fitment":true,"ask_price":false,"ask_stock":false,"cannot_verify_vehicle":false,"explicit_staff_request":false}},"confidence":0.95}}

ตัวอย่าง 3:
User: "ปีรุ่น 2022 ครับ รถริว่า S เครื่อง 1.5"
Assistant: "ให้ดูของคันนี้ใช่ไหมครับ"
User: "ขอเปลี่ยนเป็นอีกคันครับ ริว่า S เครื่อง 2.0 ของผมอีกคัน"
JSON:
{{"reasoning_th":"ลูกค้าเปลี่ยนจากคันแรก (ริว่า S 2022 1.5) เป็นรถอีกคันของตนเอง (ริว่า S 2.0) จึงตั้งคันแรกเป็น replaced และสร้าง frame ใหม่โดยไม่ดึงปี 2022 มาใช้","vehicles":[{{"frame_id":"v1","owner_label":"self_car_1","is_customer_target":false,"family":"ริว่า","model":"ริว่า S","model_year":2022,"registration_year":null,"purchase_year":null,"engine_l":"1.5","fuel_type":null,"evidence_quotes":["ปีรุ่น 2022 ครับ รถริว่า S เครื่อง 1.5"],"status":"replaced"}},{{"frame_id":"v2","owner_label":"self_car_2","is_customer_target":true,"family":"ริว่า","model":"ริว่า S","model_year":null,"registration_year":null,"purchase_year":null,"engine_l":"2.0","fuel_type":null,"evidence_quotes":["ขอเปลี่ยนเป็นอีกคันครับ ริว่า S เครื่อง 2.0"],"status":"active"}}],"target_frame_id":"v2","ambiguous_target":false,"mentioned_skus":[],"cumulative_intents":{{"ask_fitment":true,"ask_price":false,"ask_stock":false,"cannot_verify_vehicle":false,"explicit_staff_request":false}},"confidence":0.95}}

ตัวอย่าง 4:
User: "ขอราคา R2 วันนี้กับจำนวนที่รับได้จริงก่อนโอนค่ะ ไม่ได้ถามเรื่องรุ่นรถ"
JSON:
{{"reasoning_th":"ลูกค้าระบุ SKU R2 โดยตรงและถามทั้งราคาและจำนวนสินค้าที่รับได้จริง (สต๊อก) โดยไม่ถามเรื่องรุ่นรถ","vehicles":[],"target_frame_id":null,"ambiguous_target":false,"mentioned_skus":["R2"],"cumulative_intents":{{"ask_fitment":false,"ask_price":true,"ask_stock":true,"cannot_verify_vehicle":false,"explicit_staff_request":false}},"confidence":0.98}}"""


def _render_prompt(system_text: str, user_text: str, model_size: str) -> str:
    if model_size == "12b":
        return f"<start_of_turn>user\n{system_text}\n\n{user_text}<end_of_turn>\n<start_of_turn>model\n"
    # Typhoon 2.5 Qwen3 4B ChatML with proper system role
    return (
        f"<|im_start|>system\n{system_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _extract_json_blob(text: str) -> Optional[Dict[str, Any]]:
    cleaned = _THINK_RE.sub("", text).strip()
    m = _FENCE_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = cleaned[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _valid_state(payload: dict) -> bool:
    """Check the fields used for routing before converting model output to vehicle frames."""
    vehicles = payload.get("vehicles")
    intents = payload.get("cumulative_intents")
    if not isinstance(vehicles, list) or not isinstance(intents, dict):
        return False
    if not all(isinstance(value, bool) for value in intents.values()):
        return False
    if not isinstance(payload.get("ambiguous_target", False), bool):
        return False
    skus = payload.get("mentioned_skus", [])
    if not isinstance(skus, list) or not all(isinstance(sku, str) for sku in skus):
        return False
    for vehicle in vehicles:
        if not isinstance(vehicle, dict) or not isinstance(vehicle.get("is_customer_target"), bool):
            return False
        quotes = vehicle.get("evidence_quotes", [])
        if not isinstance(quotes, list) or not all(isinstance(quote, str) for quote in quotes):
            return False
    return True


def _to_int_or_none(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _to_str_or_none(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def extract_dst(
    messages: List[Dict[str, str]],
    known_families: List[str],
    known_models: List[str],
    known_skus: List[str],
    model_size: str = "4b",
    timeout: int = 120,
) -> DSTExtraction:
    """Run LLM-based Multi-Frame DST extraction via local Ollama."""
    prep = preprocess_messages(messages)
    transcript_lines = []
    for idx, msg in enumerate(messages):
        role_th = "ลูกค้า" if msg.get("role") == "user" else "บอท"
        transcript_lines.append(f"[{idx}] {role_th}: {msg.get('content', '')}")

    user_payload = "บทสนทนา:\n" + "\n".join(transcript_lines)
    if prep["hints"]:
        user_payload += "\n\nคำแนะนำหน่วย/พ.ศ. เบื้องต้น (Hints):\n" + json.dumps(
            prep["hints"], ensure_ascii=False
        )
    user_payload += "\n\nจงสกัดเป็น JSON ตามรูปแบบที่กำหนดเท่านั้น:"

    system_text = _build_system_prompt(known_families, known_models, known_skus)
    rendered = _render_prompt(system_text, user_payload, model_size)

    model = MODEL_12B if model_size == "12b" else MODEL_4B
    stop = ["<end_of_turn>"] if model_size == "12b" else ["<|im_end|>", "<|im_start|>"]
    body = {
        "model": model,
        "stream": False,
        "raw": True,
        "prompt": rendered,
        "options": {
            "temperature": 0,
            "seed": 17,
            "num_ctx": 4096,
            "num_predict": 600,
            "stop": stop,
        },
    }

    started = time.perf_counter()
    raw_reply = ""
    telemetry: Dict[str, Any] = {}
    try:
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            result = json.load(resp)
            raw_reply = result.get("response", "")
            telemetry = {
                "load_ms": round(result.get("load_duration", 0) / 1e6, 2),
                "prompt_eval_ms": round(result.get("prompt_eval_duration", 0) / 1e6, 2),
                "prompt_eval_count": result.get("prompt_eval_count", 0),
                "eval_ms": round(result.get("eval_duration", 0) / 1e6, 2),
                "eval_count": result.get("eval_count", 0),
                "done_reason": result.get("done_reason"),
                "resident_vram_bytes": None,
            }
        try:
            with _LOCAL_OPENER.open(OLLAMA_PS_URL, timeout=5) as ps_resp:
                loaded = json.load(ps_resp).get("models", [])
                telemetry["resident_vram_bytes"] = next(
                    (m.get("size_vram") for m in loaded if m.get("name", "").lower() == model.lower()),
                    None,
                )
        except (OSError, ValueError, urllib.error.URLError):
            pass
    except (OSError, ValueError, urllib.error.URLError) as exc:
        elapsed = round((time.perf_counter() - started) * 1000)
        return DSTExtraction(
            reasoning_th="ไม่สามารถเชื่อมต่อโมเดลสกัดข้อมูลได้",
            ambiguous_target=True,
            parse_error=f"ollama_error: {exc}",
            raw_output=raw_reply,
            latency_ms=elapsed,
            telemetry=telemetry,
        )

    elapsed = round((time.perf_counter() - started) * 1000)
    parsed = _extract_json_blob(raw_reply)
    if not isinstance(parsed, dict) or not _valid_state(parsed):
        return DSTExtraction(
            reasoning_th="ผลสกัด JSON ไม่สมบูรณ์ จึงส่งต่อให้พนักงานตรวจสอบอย่างปลอดภัย",
            ambiguous_target=True,
            parse_error="json_parse_failed" if not isinstance(parsed, dict) else "invalid_state_fields",
            raw_output=raw_reply,
            latency_ms=elapsed,
            telemetry=telemetry,
        )

    vehicles: List[VehicleFrame] = []
    for idx, v in enumerate(parsed.get("vehicles") or []):
        vehicles.append(
            VehicleFrame(
                frame_id=str(v.get("frame_id") or f"v{idx+1}"),
                owner_label=str(v.get("owner_label") or "self"),
                is_customer_target=bool(v.get("is_customer_target", True)),
                family=_to_str_or_none(v.get("family")),
                model=_to_str_or_none(v.get("model")),
                raw_model_mention=_to_str_or_none(v.get("raw_model_mention")),
                model_year=_to_int_or_none(v.get("model_year")),
                registration_year=_to_int_or_none(v.get("registration_year")),
                purchase_year=_to_int_or_none(v.get("purchase_year")),
                engine_l=_to_str_or_none(v.get("engine_l")),
                fuel_type=_to_str_or_none(v.get("fuel_type")),
                evidence_quotes=[str(q) for q in (v.get("evidence_quotes") or [])],
                status=str(v.get("status") or "active"),
            )
        )

    ci_raw = parsed.get("cumulative_intents") or {}
    intents = CumulativeIntents(
        ask_fitment=bool(ci_raw.get("ask_fitment", True)),
        ask_price=bool(ci_raw.get("ask_price", False)),
        ask_stock=bool(ci_raw.get("ask_stock", False)),
        cannot_verify_vehicle=bool(ci_raw.get("cannot_verify_vehicle", False)),
        explicit_staff_request=bool(ci_raw.get("explicit_staff_request", False)),
    )

    mentioned_skus = [str(s).strip().upper() for s in (parsed.get("mentioned_skus") or []) if str(s).strip()]

    try:
        conf = float(parsed.get("confidence", 0.8))
    except (TypeError, ValueError):
        conf = 0.8

    return DSTExtraction(
        reasoning_th=str(parsed.get("reasoning_th") or ""),
        vehicles=vehicles,
        target_frame_id=_to_str_or_none(parsed.get("target_frame_id")),
        ambiguous_target=bool(parsed.get("ambiguous_target", False)),
        mentioned_skus=mentioned_skus,
        cumulative_intents=intents,
        confidence=conf,
        parse_error=None,
        raw_output=raw_reply,
        latency_ms=elapsed,
        telemetry=telemetry,
    )
