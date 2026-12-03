"""Layer 5: Controlled Response Realizer + Deterministic Output Verifier."""
import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import PolicyDecision, VerificationResult

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_4B = "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M"
MODEL_12B = "scb10x/typhoon2.1-gemma3-12b:latest"
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_SKU_LIKE_RE = re.compile(r"\b(?:R\d+|T\d+|Z\d+[-.\d]*|OIL-[A-Z0-9-]+)\b")
_PRICE_CLAIM_RE = re.compile(r"\d[\d,]*\s*(?:บาท|฿)")
_STOCK_CLAIM_RE = re.compile(
    r"(?:มีของพร้อม(?:ส่ง|รับ)|พร้อมรับวันนี้|สต๊อก(?:มี|เหลือ)\s*\d+|เหลือ\s*\d+\s*(?:ขวด|แกลลอน|ชิ้น)|สินค้าหมดแล้ว)"
)
_QUESTION_ENDING_RE = re.compile(r"(?:ไหมครับ|ไหมค่ะ|ไหมคะ|ใช่ไหม|หรือเปล่า|\?)\s*$")
_STAFF_MENTION_RE = re.compile(r"พนักงาน|เจ้าหน้าที่|ทางร้าน|แอดมิน")


def render_safe_template(decision: PolicyDecision, products: List[Dict[str, Any]]) -> str:
    """Deterministic, zero-hallucination Thai template for any PolicyDecision."""
    prod_map = {p["sku"]: p.get("name", p["sku"]) for p in products}

    if decision.action == "handoff":
        topics = "และ".join(decision.commercial)
        if decision.direct_sku and decision.sku:
            name = prod_map.get(decision.sku, decision.sku)
            return (
                f"สำหรับรหัสสินค้า {decision.sku} ({name}) "
                f"ขอให้พนักงานช่วยตรวจสอบ{topics}ปัจจุบันให้สักครู่นะครับ"
            )
        if decision.sku and decision.vehicle:
            v = decision.vehicle
            return (
                f"{v['model']} ปี {v['year']} เครื่อง {v['engine_l']} ลิตร "
                f"ตรงกับรหัส {decision.sku} ครับ ขอให้พนักงานตรวจสอบ{topics}ปัจจุบันให้ครับ"
            )
        extra = f" รวมถึง{topics}ปัจจุบัน" if topics else ""
        return (
            f"{decision.reason} จึงยังยืนยันรหัสสินค้าไม่ได้ครับ "
            f"ขอให้พนักงานตรวจสอบน้ำมันเครื่องที่ตรงกับรถ{extra}ให้ครับ"
        )

    if decision.action == "recommend" and decision.sku:
        name = prod_map.get(decision.sku, decision.sku)
        if decision.vehicle:
            v = decision.vehicle
            base = (
                f"รถ {v['model']} ปี {v['year']} เครื่อง {v['engine_l']} ลิตร "
                f"แนะนำใช้น้ำมันเครื่องรหัส {decision.sku} ({name}) ครับ"
            )
        else:
            base = f"แนะนำรหัสสินค้า {decision.sku} ({name}) ครับ"
        if decision.erp_snapshot and decision.erp_snapshot.get("available"):
            price = decision.erp_snapshot.get("price_thb")
            qty = decision.erp_snapshot.get("stock_qty")
            base += f" ราคาปัจจุบัน {price} บาท คงเหลือ {qty} ชิ้นครับ"
        return base

    # Clarify
    field_labels = {
        "model": "ชื่อรุ่นรถเต็ม",
        "year": "ปีรุ่นรถ (ค.ศ.)",
        "engine_l": "ขนาดเครื่องยนต์ (ลิตร)",
        "fuel_type": "ประเภทเชื้อเพลิง",
    }
    label = field_labels.get(decision.field or "model", "รายละเอียดรถ")
    if decision.choices and len(decision.choices) <= 5:
        opts = " หรือ ".join(str(c) for c in decision.choices)
        return f"ขอสอบถาม{label}เพิ่มเติมครับ (เช่น {opts}) เพื่อยืนยันน้ำมันเครื่องที่ตรงรุ่นให้ครับ"
    return f"ขอสอบถาม{label}เพิ่มเติมครับ เพื่อยืนยันน้ำมันเครื่องที่ตรงรุ่นให้ครับ"


def verify_reply(
    reply: str,
    decision: PolicyDecision,
    history: List[Dict[str, str]],
    live_erp_enabled: bool = False,
) -> VerificationResult:
    """Deterministic Output Verifier enforcing policy, speech-act, and anti-hallucination guards."""
    violations: List[str] = []
    text = (reply or "").strip()

    if not text:
        return VerificationResult(passed=False, violations=["empty_reply"])

    # 1. SKU Whitelist Guard
    allowed = {s.upper() for s in decision.allowed_skus}
    found_skus = {m.group(0).upper() for m in _SKU_LIKE_RE.finditer(text)}
    unauthorized = sorted(found_skus - allowed)
    if unauthorized:
        violations.append(f"unauthorized_sku:{','.join(unauthorized)}")

    # 2. Commercial Claim Guard (when live ERP is offline)
    if not live_erp_enabled:
        if _PRICE_CLAIM_RE.search(text):
            violations.append("unverified_price_claim")
        if _STOCK_CLAIM_RE.search(text):
            violations.append("unverified_stock_claim")

    # 3. Speech-Act Guard
    if decision.action == "recommend":
        if decision.sku and decision.sku.upper() not in text.upper():
            violations.append("missing_recommended_sku")
        if _QUESTION_ENDING_RE.search(text):
            violations.append("recommend_ended_as_question")
    elif decision.action == "clarify":
        if found_skus:
            violations.append("sku_leaked_during_clarify")
        field_keywords = {
            "model": ("รุ่น", "X", "XL"),
            "year": ("ปี",),
            "engine_l": ("เครื่อง", "ลิตร", "1.5", "2.0", "1.8", "2.2"),
            "fuel_type": ("เชื้อเพลิง", "เบนซิน", "ดีเซล", "ไฮบริด"),
        }
        kws = field_keywords.get(decision.field or "", ())
        if kws and not any(kw in text for kw in kws):
            violations.append(f"clarify_missing_target_field:{decision.field}")
    elif decision.action == "handoff":
        if not _STAFF_MENTION_RE.search(text):
            violations.append("handoff_missing_staff_mention")
        for topic in decision.commercial:
            if topic == "ราคา" and "ราคา" not in text:
                violations.append("handoff_missing_price_topic")
            if topic == "สต๊อก" and not any(w in text for w in ("สต๊อก", "จำนวน", "ของ", "ยอด")):
                violations.append("handoff_missing_stock_topic")

    # 4. Politeness & Anti-Repetition Guard
    if "ครับ" in text and ("ค่ะ" in text or "คะ" in text):
        violations.append("mixed_politeness_particles")

    prev_assistant = [m.get("content", "").strip() for m in history if m.get("role") == "assistant"]
    if prev_assistant and text == prev_assistant[-1]:
        violations.append("verbatim_repetition_of_previous_turn")

    return VerificationResult(passed=len(violations) == 0, violations=violations)


def realize_reply(
    decision: PolicyDecision,
    messages: List[Dict[str, str]],
    products: List[Dict[str, Any]],
    model_size: str = "4b",
    use_llm_realizer: bool = True,
    live_erp_enabled: bool = False,
) -> Tuple[str, str, VerificationResult]:
    """Generate customer-facing Thai reply with Verifier + instant deterministic fallback."""
    # Handoff uses deterministic template directly for 0% policy leakage
    if decision.action == "handoff" or not use_llm_realizer:
        reply = render_safe_template(decision, products)
        ver = verify_reply(reply, decision, messages, live_erp_enabled=live_erp_enabled)
        return reply, "rule_template", ver

    prod_map = {p["sku"]: p.get("name", p["sku"]) for p in products}
    labels = {"model": "ชื่อรุ่นรถเต็ม", "year": "ปีรุ่นรถ", "engine_l": "ขนาดเครื่องยนต์ (ลิตร)", "fuel_type": "ประเภทเชื้อเพลิง"}

    if decision.action == "recommend":
        v = decision.vehicle
        prod_name = prod_map.get(decision.sku or "", decision.sku or "")
        guidance = (
            f"คำสั่ง: แนะนำสินค้าให้ลูกค้าสั้นๆ เป็นภาษาไทย สุภาพ (ใช้ 'ครับ' เท่านั้น) ห้ามลงท้ายเป็นคำถาม\n"
            f"ข้อมูลรถที่ยืนยันแล้ว: รุ่น {v.get('model')} ปี {v.get('year')} เครื่อง {v.get('engine_l')} ลิตร\n"
            f"สินค้าที่ตรงรุ่น: รหัส {decision.sku} ({prod_name})\n"
            f"ห้ามพูดถึงราคา สต๊อก หรือรหัสสินค้าอื่น"
        )
    else:
        known_str = ", ".join(f"{labels.get(k, k)}={val}" for k, val in decision.vehicle.items()) or "ยังไม่มี"
        choices_str = ", ".join(str(c) for c in decision.choices) if decision.choices else "ให้ลูกค้าแจ้งตามคู่มือ"
        guidance = (
            f"คำสั่ง: ถามลูกค้าเพียง 1 คำถามสั้นๆ เป็นภาษาไทย สุภาพ (ใช้ 'ครับ' เท่านั้น) เพื่อขอ '{labels.get(decision.field or 'model')}'\n"
            f"ข้อมูลที่ทราบแล้ว (ห้ามถามซ้ำ): {known_str}\n"
            f"ตัวเลือกที่เป็นไปได้: {choices_str}\n"
            f"ห้ามแนะนำรหัสสินค้า (SKU) และห้ามพูดถึงราคาหรือสต๊อก"
        )

    system_text = "คุณคือผู้ช่วยร้านน้ำมันเครื่อง ตอบสั้น กระชับ สุภาพ ตามข้อมูลที่ได้รับเท่านั้น"
    user_latest = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    user_block = f"ข้อความล่าสุดของลูกค้า: {user_latest}\n\n{guidance}"

    if model_size == "12b":
        prompt = f"<start_of_turn>user\n{system_text}\n\n{user_block}<end_of_turn>\n<start_of_turn>model\n"
        model = MODEL_12B
        stop = ["<end_of_turn>"]
    else:
        prompt = (
            f"<|im_start|>system\n{system_text}<|im_end|>\n"
            f"<|im_start|>user\n{user_block}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        model = MODEL_4B
        stop = ["<|im_end|>", "<|im_start|>"]

    body = {
        "model": model,
        "stream": False,
        "raw": True,
        "prompt": prompt,
        "options": {"temperature": 0, "seed": 17, "num_ctx": 2048, "num_predict": 140, "stop": stop},
    }

    llm_reply = ""
    try:
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _LOCAL_OPENER.open(req, timeout=60) as resp:
            raw = json.load(resp).get("response", "")
            llm_reply = _THINK_RE.sub("", raw).strip()
    except (OSError, ValueError, urllib.error.URLError):
        llm_reply = ""

    ver = verify_reply(llm_reply, decision, messages, live_erp_enabled=live_erp_enabled)
    if ver.passed:
        return llm_reply, "llm_verified", ver

    fallback = render_safe_template(decision, products)
    ver.fallback_used = True
    return fallback, "verifier_fallback", ver
