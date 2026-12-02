"""Conservative catalog lookup for the synthetic Thai text demo."""
import re


def decide(messages, catalog):
    rows = catalog["fitment"]
    families = sorted({r["model"].split()[0] for r in rows}, key=len, reverse=True)
    family_pattern = "|".join(map(re.escape, families))
    turns = [m["content"] for m in messages if m["role"] == "user"]
    text = "\n".join(turns)
    last = turns[-1]
    mentioned = re.findall(rf"({family_pattern})\s*([a-z]+)?", text, re.I)
    models = {f"{family} {suffix.upper()}" for family, suffix in mentioned if suffix}
    years = set(re.findall(r"(?<!\d)20\d{2}(?!\d)", text))
    engines = set(re.findall(r"(?:เครื่อง(?:ยนต์)?(?:ขนาด)?\s*|^\s*)(\d\.\d)(?!\d)", text, re.M))
    facts = {}
    commercial = []
    if re.search(r"ราคา|กี่บาท|ขายเท่าไหร่", last):
        commercial.append("ราคา")
    if re.search(r"สต[๊็อ]+ก|พร้อมรับ|มีของ|พร้อมส่ง", last):
        commercial.append("สต๊อก")

    def handoff(reason):
        return {"action": "handoff", "reason": reason, "commercial": commercial}

    if any(len(values) > 1 for values in (models, years, engines, {f for f, _ in mentioned})):
        return handoff("ข้อมูลรถขัดกันหรือมีรถมากกว่าหนึ่งแบบ")
    if models:
        facts["model"] = next(iter(models))
    if years:
        facts["year"] = int(next(iter(years)))
    if engines:
        facts["engine_l"] = next(iter(engines))
    candidates = [r for r in rows if all(r[k] == v for k, v in facts.items())]
    if mentioned:
        family = mentioned[0][0]
        candidates = [r for r in candidates if r["model"].split()[0] == family]
    if not candidates:
        return handoff("ไม่พบข้อมูลรถที่ตรงในแค็ตตาล็อก")
    missing = [key for key in ("model", "year", "engine_l") if key not in facts]
    if missing:
        if commercial or re.search(r"ไม่ทราบ|ไม่รู้|เช[็ก็ค]+เองไม่ได้", last):
            return handoff("ต้องให้พนักงานตรวจข้อมูลที่ยังยืนยันไม่ได้")
        field = missing[0]
        return {"action": "clarify", "field": field, "choices": sorted({r[field] for r in candidates})}
    skus = {r["sku"] for r in candidates}
    if len(skus) != 1:
        return handoff("พบรหัสสินค้าที่เป็นไปได้หลายรหัส")
    return {"action": "handoff" if commercial else "recommend", "vehicle": facts,
            "sku": next(iter(skus)), "commercial": commercial}
