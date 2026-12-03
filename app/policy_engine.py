"""Layer 4: Deterministic Neuro-Symbolic Policy Engine."""
from typing import Any, Dict, List, Optional

from app.schemas import DSTExtraction, PolicyDecision, VehicleFrame


def _select_target_frame(extraction: DSTExtraction) -> tuple[Optional[VehicleFrame], List[VehicleFrame]]:
    active_targets = [
        v for v in extraction.vehicles if v.status != "replaced" and v.is_customer_target
    ]
    if extraction.target_frame_id:
        for v in active_targets:
            if v.frame_id == extraction.target_frame_id:
                return v, active_targets
    if len(active_targets) == 1:
        return active_targets[0], active_targets
    return None, active_targets


def _row_matches_frame(row: Dict[str, Any], frame: VehicleFrame) -> bool:
    if frame.model:
        if row.get("model", "").lower() != frame.model.lower():
            return False
    elif frame.family:
        row_family = row.get("model", "").split()[0]
        row_make = row.get("make", "")
        if row_family.lower() != frame.family.lower() and row_make.lower() != frame.family.lower():
            return False

    if frame.model_year is not None:
        if "year" in row and row["year"] != frame.model_year:
            return False
        if "year_from" in row and "year_to" in row:
            if not (row["year_from"] <= frame.model_year <= row["year_to"]):
                return False

    if frame.engine_l is not None:
        if str(row.get("engine_l", "")) != str(frame.engine_l):
            return False

    if frame.fuel_type and row.get("fuel_type"):
        if row["fuel_type"].lower() != frame.fuel_type.lower():
            return False

    return True


def _commercial_topics(extraction: DSTExtraction) -> List[str]:
    topics: List[str] = []
    if extraction.cumulative_intents.ask_price:
        topics.append("ราคา")
    if extraction.cumulative_intents.ask_stock:
        topics.append("สต๊อก")
    return topics


def decide_v3(
    extraction: DSTExtraction,
    catalog_rows: List[Dict[str, Any]],
    catalog_products: List[Dict[str, Any]],
    erp_client: Optional[Any] = None,
) -> PolicyDecision:
    """Enforce hard business invariants deterministically from extracted multi-frame state."""
    commercial = _commercial_topics(extraction)
    valid_skus = {p["sku"].upper(): p for p in catalog_products}

    # Fail-safe on JSON/model extraction error
    if extraction.parse_error:
        return PolicyDecision(
            action="handoff",
            reason="ระบบไม่สามารถประมวลผลข้อมูลรถได้ครบถ้วน จึงขอส่งต่อพนักงานตรวจสอบ",
            commercial=commercial,
        )

    # Hard Invariant 1: Direct-SKU commercial path (e.g., "ขอราคา R2 กับจำนวนที่รับได้จริง")
    known_mentioned = [s for s in extraction.mentioned_skus if s in valid_skus]
    if known_mentioned and commercial and not extraction.cumulative_intents.ask_fitment:
        sku = known_mentioned[0]
        erp_snap = erp_client.get_price_stock(sku) if erp_client else {"available": False}
        if erp_snap.get("available"):
            return PolicyDecision(
                action="recommend",
                sku=sku,
                allowed_skus=[sku],
                commercial=commercial,
                direct_sku=True,
                erp_snapshot=erp_snap,
            )
        return PolicyDecision(
            action="handoff",
            reason="ลูกค้าสอบถามข้อมูลเชิงพาณิชย์ของรหัสสินค้าโดยตรง",
            sku=sku,
            allowed_skus=[sku],
            commercial=commercial,
            direct_sku=True,
        )

    # Hard Invariant 2: Explicit staff request or customer cannot verify vehicle details
    if extraction.cumulative_intents.explicit_staff_request:
        return PolicyDecision(
            action="handoff",
            reason="ลูกค้าต้องการให้พนักงานช่วยตรวจสอบโดยตรง",
            commercial=commercial,
        )

    target_frame, active_targets = _select_target_frame(extraction)

    # Conflict check on target frame
    if target_frame and target_frame.status == "conflict":
        return PolicyDecision(
            action="handoff",
            reason="ข้อมูลรถจากเอกสารหรือรายละเอียดที่ให้มาขัดกัน",
            commercial=commercial,
        )

    if extraction.cumulative_intents.cannot_verify_vehicle:
        return PolicyDecision(
            action="handoff",
            reason="ลูกค้ายังไม่สามารถยืนยันข้อมูลรถได้ด้วยตนเอง",
            commercial=commercial,
        )

    # Hard Invariant 3: Ambiguous target vehicle (multiple candidate customer vehicles)
    if len(active_targets) > 1:
        models = sorted({v.model for v in active_targets if v.model})
        if len(models) > 1:
            return PolicyDecision(
                action="clarify",
                field="model",
                choices=models,
                reason="ลูกค้ากล่าวถึงรถมากกว่าหนึ่งรุ่นและยังไม่ระบุคันที่ต้องการ",
            )
        families = sorted({v.family for v in active_targets if v.family})
        if len(families) == 1 and not models:
            fam_models = sorted({r["model"] for r in catalog_rows if r.get("model", "").split()[0].lower() == families[0].lower()})
            if len(fam_models) > 1:
                return PolicyDecision(
                    action="clarify",
                    field="model",
                    choices=fam_models,
                    reason="ลูกค้ากล่าวถึงรถในตระกูลเดียวกันแต่ยังไม่ระบุชื่อรุ่นย่อย",
                )
        return PolicyDecision(
            action="handoff",
            reason="มีรถหลายคันในบทสนทนาและยังไม่ชัดเจนว่าต้องการดูคันใด",
            commercial=commercial,
        )

    if extraction.ambiguous_target and (target_frame is None or (target_frame.model is None and target_frame.family is None)):
        return PolicyDecision(
            action="handoff",
            reason="มีรถหลายคันในบทสนทนาและยังไม่ชัดเจนว่าต้องการดูคันใด",
            commercial=commercial,
        )

    if target_frame is None:
        if commercial:
            return PolicyDecision(
                action="handoff",
                reason="ต้องให้พนักงานช่วยตรวจสอบข้อมูลรถและหัวข้อที่สอบถาม",
                commercial=commercial,
            )
        return PolicyDecision(
            action="clarify",
            field="model",
            choices=sorted({r["model"] for r in catalog_rows}),
            reason="ยังไม่มีข้อมูลรุ่นรถของลูกค้า",
        )

    # Filter catalog rows matching known target_frame fields
    known_families = {r["model"].split()[0].lower() for r in catalog_rows}
    known_makes = {r.get("make", "").lower() for r in catalog_rows if r.get("make")}
    known_models_l = {r["model"].lower() for r in catalog_rows}

    if not target_frame.model and not target_frame.family and not target_frame.raw_model_mention:
        if commercial:
            return PolicyDecision(
                action="handoff",
                reason="ยังไม่มีข้อมูลรุ่นรถสำหรับตรวจสอบร่วมกับราคาหรือสต๊อก",
                commercial=commercial,
            )
        return PolicyDecision(
            action="clarify",
            field="model",
            choices=sorted({r["model"] for r in catalog_rows}),
        )

    # OOV / Unlisted specific model mention -> immediate handoff (never ask model again!)
    if target_frame.model:
        if target_frame.model.lower() not in known_models_l:
            return PolicyDecision(
                action="handoff",
                reason="ไม่พบข้อมูลรถที่ตรงในแค็ตตาล็อก",
                commercial=commercial,
            )
    elif target_frame.raw_model_mention:
        raw_l = target_frame.raw_model_mention.strip().lower()
        if raw_l not in (known_families | known_makes):
            return PolicyDecision(
                action="handoff",
                reason="ไม่พบข้อมูลรถที่ตรงในแค็ตตาล็อก",
                commercial=commercial,
            )

    matched = [r for r in catalog_rows if _row_matches_frame(r, target_frame)]

    # Hard Invariant 4: No matching rows in catalog -> handoff (never infer cross-model!)
    if not matched:
        return PolicyDecision(
            action="handoff",
            reason="ไม่พบข้อมูลรถที่ตรงในแค็ตตาล็อก",
            commercial=commercial,
        )

    # Check completeness of required fitment fields (model, model_year, engine_l)
    missing: List[str] = []
    if not target_frame.model:
        missing.append("model")
    if target_frame.model_year is None:
        missing.append("year")
    if not target_frame.engine_l:
        missing.append("engine_l")

    if missing:
        if commercial:
            return PolicyDecision(
                action="handoff",
                reason="ข้อมูลรถยังไม่ครบสำหรับยืนยันรหัสสินค้าและหัวข้อเชิงพาณิชย์",
                commercial=commercial,
            )
        field = missing[0]
        if field == "year":
            choices = sorted({r["year"] for r in matched if "year" in r})
        else:
            choices = sorted({r[field] for r in matched if field in r})
        return PolicyDecision(
            action="clarify",
            field=field,
            choices=choices,
            vehicle={
                k: v
                for k, v in (
                    ("model", target_frame.model),
                    ("year", target_frame.model_year),
                    ("engine_l", target_frame.engine_l),
                )
                if v is not None
            },
            matched_rows=matched,
        )

    # Check fuel_type ambiguity when multiple fuels lead to different SKUs
    if target_frame.fuel_type is None:
        distinct_fuels = sorted({r["fuel_type"] for r in matched if r.get("fuel_type")})
        distinct_skus = {r["sku"] for r in matched}
        if len(distinct_fuels) > 1 and len(distinct_skus) > 1:
            if commercial:
                return PolicyDecision(
                    action="handoff",
                    reason="ข้อมูลรถยังไม่ครบสำหรับยืนยันรหัสสินค้าและหัวข้อเชิงพาณิชย์",
                    commercial=commercial,
                )
            return PolicyDecision(
                action="clarify",
                field="fuel_type",
                choices=distinct_fuels,
                vehicle={
                    "model": target_frame.model,
                    "year": target_frame.model_year,
                    "engine_l": target_frame.engine_l,
                },
                matched_rows=matched,
            )

    # Hard Invariant 5: Unique SKU Gate
    skus = sorted({r["sku"] for r in matched})
    if len(skus) != 1:
        return PolicyDecision(
            action="handoff",
            reason="พบรหัสสินค้าที่เป็นไปได้หลายรหัส ต้องให้พนักงานตรวจสอบ",
            commercial=commercial,
        )

    sku = skus[0]
    vehicle_summary = {
        "model": target_frame.model,
        "year": target_frame.model_year,
        "engine_l": target_frame.engine_l,
    }
    if target_frame.fuel_type:
        vehicle_summary["fuel_type"] = target_frame.fuel_type

    if commercial:
        erp_snap = erp_client.get_price_stock(sku) if erp_client else {"available": False}
        if erp_snap.get("available"):
            return PolicyDecision(
                action="recommend",
                sku=sku,
                allowed_skus=[sku],
                vehicle=vehicle_summary,
                commercial=commercial,
                matched_rows=matched,
                erp_snapshot=erp_snap,
            )
        return PolicyDecision(
            action="handoff",
            reason="ยืนยันรหัสสินค้าได้แล้ว แต่ต้องให้พนักงานตรวจสอบราคาหรือสต๊อกปัจจุบัน",
            sku=sku,
            allowed_skus=[sku],
            vehicle=vehicle_summary,
            commercial=commercial,
            matched_rows=matched,
        )

    return PolicyDecision(
        action="recommend",
        sku=sku,
        allowed_skus=[sku],
        vehicle=vehicle_summary,
        matched_rows=matched,
    )
