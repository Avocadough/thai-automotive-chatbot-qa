"""Extract customer vehicle facts with an auditable span for each observation."""
import re

OWNER = re.compile(r"(?:รถ|ของ)(?:เพื่อน|พี่ชาย|น้องสาว)|(?:รถ|ของ)(?:ผม|ฉัน|เรา)|คัน(?:แรก|ที่สอง)")
CORRECTION = re.compile(r"ขอแก้|แก้ไขเป็น|เอ๊ย|ที่ถูกคือ")
DATE_CONTEXT = re.compile(r"(จดทะเบียน|ปีทะเบียน|ซื้อ|ได้รถมือสอง)[^\s\d]{0,12}\s*$")
ENGINE = re.compile(r"(?:เครื่อง(?:ยนต์)?(?:ระบุ|ขนาด)?\s*|/\s*|^\s*)(\d\.\d)(?!\d)")
YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d)")


def vehicle_evidence(messages, catalog):
    families = {row["model"].split()[0] for row in catalog["fitment"]}
    model = re.compile("(" + "|".join(map(re.escape, sorted(families))) + r")\s*([a-z]+)?", re.I)
    evidence = []
    selected = "self"
    for turn, message in enumerate(messages):
        if message["role"] != "user":
            continue
        text = message["content"]
        owners = list(OWNER.finditer(text))
        corrections = list(CORRECTION.finditer(text))
        numbered = [m.group() for m in owners if m.group().startswith("คัน")]
        if len(set(numbered)) == 1:
            selected = numbered[0]
        elif len(set(numbered)) > 1:
            selected = None
        if re.search("รถผม|รถฉัน|ของผม|ของฉัน", text):
            selected = "self"
        for field, pattern in (("model", model), ("year", YEAR), ("engine_l", ENGINE)):
            for match in pattern.finditer(text):
                owner = next((m.group() for m in reversed(owners) if m.end() <= match.start()), selected)
                if owner and not owner.startswith("คัน"):
                    owner = "other" if re.search("เพื่อน|พี่ชาย|น้องสาว", owner) else "self"
                if re.match(r"\s*(?:นั่น|นั้น|เป็น)?ของ(?:เพื่อน|พี่ชาย|น้องสาว)", text[match.end():]):
                    owner = "other"
                value = match.group().strip()
                kind = field
                if field == "model":
                    value = match[1]
                    if match[2]:
                        value += " " + match[2].upper()
                    else:
                        kind = "family"
                elif field == "year":
                    cue = DATE_CONTEXT.search(text[:match.start()])
                    if cue:
                        kind = "registration_year" if "ทะเบียน" in cue[1] else "purchase_year"
                    value = int(value)
                else:
                    value = match[1]
                correction = next((c for c in reversed(corrections) if c.end() <= match.start()), None)
                if correction and not any(e["turn"] == turn and e["field"] == kind and
                                          e["owner"] == owner and e["span"][0] >= correction.end()
                                          for e in evidence):
                    for old in evidence:
                        if old["owner"] == owner and old["field"] == kind:
                            old["active"] = False
                evidence.append(dict(turn=turn, span=match.span(), field=kind, value=value,
                                     owner=owner, active=True))
    active = [e for e in evidence if selected and e["owner"] == selected and e["active"]]
    fields = {}
    conflict = selected is None
    for field in ("model", "year", "engine_l", "family"):
        values = {e["value"] for e in active if e["field"] == field}
        if len(values) > 1:
            conflict = True
        elif values:
            fields[field] = values.pop()
    family = fields.pop("family", None)
    if "model" in fields:
        model_family = fields["model"].split()[0]
        conflict |= family is not None and family != model_family
        family = model_family
    rows = [r for r in catalog["fitment"] if not conflict and
            (not family or r["model"].split()[0] == family) and all(r[k] == v for k, v in fields.items())]
    return (fields, family, rows, conflict), evidence
