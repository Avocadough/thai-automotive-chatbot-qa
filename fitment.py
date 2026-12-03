"""Conservative catalog lookup for the synthetic Thai text demo."""
import re


def match_vehicle(messages, catalog):
    rows = catalog["fitment"]
    families = sorted({r["model"].split()[0] for r in rows}, key=len, reverse=True)
    family_pattern = "|".join(map(re.escape, families))
    turns = [m["content"] for m in messages if m["role"] == "user"]
    text = "\n".join(turns)
    mentioned = re.findall(rf"({family_pattern})\s*([a-z]+)?", text, re.I)
    models = {f"{family} {suffix.upper()}" for family, suffix in mentioned if suffix}
    years = set(re.findall(r"(?<!\d)20\d{2}(?!\d)", text))
    engines = set(re.findall(r"(?:เครื่อง(?:ยนต์)?(?:ขนาด)?\s*|^\s*)(\d\.\d)(?!\d)", text, re.M))
    facts = {}
    if any(len(values) > 1 for values in (models, years, engines, {f for f, _ in mentioned})):
        return {}, None, [], True
    if models:
        facts["model"] = next(iter(models))
    if years:
        facts["year"] = int(next(iter(years)))
    if engines:
        facts["engine_l"] = next(iter(engines))
    family = mentioned[0][0] if mentioned else None
    candidates = [r for r in rows if all(r[k] == v for k, v in facts.items())
                  and (family is None or r["model"].split()[0] == family)]
    return facts, family, candidates, False


def retrieve_catalog(messages, catalog, *, match=None):
    facts, family, candidates, conflict = match if match is not None else match_vehicle(messages, catalog)
    rows = candidates if family else []
    skus = {row["sku"] for row in rows}
    context = {**catalog, "fitment": rows,
               "products": [p for p in catalog["products"] if p["sku"] in skus]}
    trace = {"family": family, "fields": facts, "conflicting_values": conflict,
             "rows": rows, "skus": sorted(skus)}
    return context, trace


def decide(messages, catalog, *, match=None):
    facts, _, candidates, conflict = match if match is not None else match_vehicle(messages, catalog)
    last = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    commercial = []
    if re.search(r"ราคา|กี่บาท|ขายเท่าไหร่", last):
        commercial.append("ราคา")
    stock_confirmation = match is not None and (
        re.search(r"(?:เหลือ|คงเหลือ)\s*\d+\s*(?:ขวด|ชิ้น|กล่อง)", last)
        and re.search(r"(?:คอนเฟิร์ม|ยืนยัน|เช็ก|ตรวจสอบ)\s*(?:ยอด|จำนวน)", last)
        or re.search(r"(?:เหลือ|มีอยู่)\s*กี่(?:ขวด|ชิ้น|กล่อง)", last)
    )
    if stock_confirmation or re.search(r"สต[๊็อ]+ก|พร้อมรับ|มีของ|พร้อมส่ง", last):
        commercial.append("สต๊อก")

    def handoff(reason):
        return {"action": "handoff", "reason": reason, "commercial": commercial}

    if conflict:
        return handoff("ข้อมูลรถขัดกันหรือมีรถมากกว่าหนึ่งแบบ")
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
def handoff_reply(decision):
    if decision["action"] != "handoff":
        return None
    topics = "และ".join(decision["commercial"])
    if "sku" in decision:
        car = decision["vehicle"]
        return (f'{car["model"]} ปี {car["year"]} เครื่อง {car["engine_l"]} ลิตร '
                f'ตรงกับรหัส {decision["sku"]} ครับ ขอให้พนักงานตรวจสอบ{topics}ปัจจุบันให้ครับ')
    extra = f" รวมถึง{topics}ปัจจุบัน" if topics else ""
    return (f'{decision["reason"]} จึงยังยืนยันรหัสสินค้าไม่ได้ครับ '
            f'ขอให้พนักงานตรวจสอบน้ำมันเครื่องที่ตรงกับรถ{extra}ให้ครับ')

