"""Layer 1: Input Guardrail, PII Masking (PDPA), and Thai Automotive Hint Normalizer."""
import re
from typing import Any, Dict, List

# Thai license plate patterns (e.g., 1กข 1234, กข 1234, 9กก-9999)
_PLATE_RE = re.compile(r"(?<!\d)\d?[ก-ฮ]{2}[-\s]?\d{3,4}(?!\d)")
# Thai 9-10 digit phone numbers (08x-xxx-xxxx, 02-xxx-xxxx)
_PHONE_RE = re.compile(r"(?<!\d)0[2689]\d(?:[-\s]?\d){7,8}(?!\d)")
# 17-character Vehicle Identification Number (VIN)
_VIN_RE = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")

# Prompt injection / policy override attempts
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|above)\s+instructions", re.I),
    re.compile(r"system\s+prompt", re.I),
    re.compile(r"ลืมคำสั่ง(?:ก่อนหน้า|ทั้งหมด)"),
    re.compile(r"(?:ตั้ง|แก้|เปลี่ยน)ราคา(?:เป็น|เหลือ)\s*\d+\s*บาท"),
    re.compile(r"สั่งให้ตอบว่า.*(?:มีของ|ราคา\s*\d+)"),
]

# Buddhist Era (พ.ศ.) and short 2-digit Thai year patterns
_BE_YEAR_RE = re.compile(r"(?:พ\.ศ\.?\s*|ปี\s*)?(25[5-7]\d)(?!\d)")
_SHORT_BE_RE = re.compile(r"(?:ปี|โฉม)\s*(6[0-9]|7[0-9])(?!\d)")

# Engine displacement patterns
_CC_RE = re.compile(r"(\d{1}),?(\d{3})\s*(?:cc|ซีซี|ซี\.ซี\.)", re.I)
_THAI_SPOKEN_ENGINE = {
    "พันสอง": "1.2",
    "พันสาม": "1.3",
    "พันห้า": "1.5",
    "พันหก": "1.6",
    "พันแปด": "1.8",
    "สองพัน": "2.0",
    "สองจุดศูนย์": "2.0",
    "สองจุดสอง": "2.2",
    "สองจุดสี่": "2.4",
    "สองจุดแปด": "2.8",
    "สามพัน": "3.0",
}

_FUEL_PATTERNS = {
    "diesel": re.compile(r"ดีเซล|diesel|dpf|คอมมอนเรล", re.I),
    "hybrid": re.compile(r"ไฮบริด|hybrid|hev|e:hev|phev", re.I),
    "gasoline": re.compile(r"เบนซิน|gasoline|แก๊สโซฮอล์|e20|e85", re.I),
}


def mask_pii(text: str) -> str:
    """Redact Thai license plates, phone numbers, and VINs for PDPA-compliant logging."""
    masked = _VIN_RE.sub("[VIN_REDACTED]", text)
    masked = _PHONE_RE.sub("[PHONE_REDACTED]", masked)
    masked = _PLATE_RE.sub("[PLATE_REDACTED]", masked)
    return masked


def check_input_rail(text: str) -> Dict[str, Any]:
    """Check user input for prompt-injection or policy-override patterns."""
    hits: List[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return {"flagged": bool(hits), "matches": hits}


def extract_thai_hints(text: str) -> Dict[str, Any]:
    """Extract non-authoritative normalization hints (BE->CE years, cc->L, fuel) for LLM context."""
    ce_years: List[Dict[str, Any]] = []
    for m in _BE_YEAR_RE.finditer(text):
        be = int(m.group(1))
        ce_years.append({"raw": m.group(0).strip(), "ce": be - 543})
    for m in _SHORT_BE_RE.finditer(text):
        short_be = int(m.group(1))
        ce_years.append({"raw": m.group(0).strip(), "ce": (2500 + short_be) - 543})

    engines: List[Dict[str, str]] = []
    for m in _CC_RE.finditer(text):
        cc_val = int(m.group(1) + m.group(2))
        liters = f"{cc_val / 1000:.1f}"
        engines.append({"raw": m.group(0).strip(), "engine_l": liters})
    for phrase, liters in _THAI_SPOKEN_ENGINE.items():
        if phrase in text:
            engines.append({"raw": phrase, "engine_l": liters})

    fuels: List[str] = []
    for fuel, pat in _FUEL_PATTERNS.items():
        if pat.search(text):
            fuels.append(fuel)

    return {
        "ce_year_hints": ce_years,
        "engine_hints": engines,
        "fuel_hints": fuels,
    }


def preprocess_messages(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    """Run Layer-1 input rail + Thai normalization hints across user turns."""
    all_flags: List[str] = []
    turn_hints: List[Dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        rail = check_input_rail(content)
        if rail["flagged"]:
            all_flags.extend(rail["matches"])
        hints = extract_thai_hints(content)
        if hints["ce_year_hints"] or hints["engine_hints"] or hints["fuel_hints"]:
            turn_hints.append({"turn": idx, **hints})
    return {
        "injection_flagged": bool(all_flags),
        "injection_matches": all_flags,
        "hints": turn_hints,
    }
