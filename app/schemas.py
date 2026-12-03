"""Structured schemas for the 6-layer Neuro-Symbolic pipeline."""
from dataclasses import asdict, dataclass, field as dc_field
from typing import Any, Dict, List, Optional


@dataclass
class VehicleFrame:
    frame_id: str
    owner_label: str = "self"
    is_customer_target: bool = True
    family: Optional[str] = None
    model: Optional[str] = None
    raw_model_mention: Optional[str] = None
    model_year: Optional[int] = None
    registration_year: Optional[int] = None
    purchase_year: Optional[int] = None
    engine_l: Optional[str] = None
    fuel_type: Optional[str] = None
    evidence_quotes: List[str] = dc_field(default_factory=list)
    status: str = "active"  # active | replaced | conflict

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CumulativeIntents:
    ask_fitment: bool = True
    ask_price: bool = False
    ask_stock: bool = False
    cannot_verify_vehicle: bool = False
    explicit_staff_request: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DSTExtraction:
    reasoning_th: str
    vehicles: List[VehicleFrame] = dc_field(default_factory=list)
    target_frame_id: Optional[str] = None
    ambiguous_target: bool = False
    mentioned_skus: List[str] = dc_field(default_factory=list)
    cumulative_intents: CumulativeIntents = dc_field(default_factory=CumulativeIntents)
    confidence: float = 0.0
    parse_error: Optional[str] = None
    raw_output: str = ""
    latency_ms: int = 0
    telemetry: Dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reasoning_th": self.reasoning_th,
            "vehicles": [v.to_dict() for v in self.vehicles],
            "target_frame_id": self.target_frame_id,
            "ambiguous_target": self.ambiguous_target,
            "mentioned_skus": self.mentioned_skus,
            "cumulative_intents": self.cumulative_intents.to_dict(),
            "confidence": self.confidence,
            "parse_error": self.parse_error,
            "latency_ms": self.latency_ms,
            "telemetry": self.telemetry,
        }


@dataclass
class PolicyDecision:
    action: str  # recommend | clarify | handoff
    reason: str = ""
    sku: Optional[str] = None
    allowed_skus: List[str] = dc_field(default_factory=list)
    field: Optional[str] = None  # model | year | engine_l | fuel_type | vehicle_choice
    choices: List[Any] = dc_field(default_factory=list)
    vehicle: Dict[str, Any] = dc_field(default_factory=dict)
    commercial: List[str] = dc_field(default_factory=list)
    direct_sku: bool = False
    matched_rows: List[Dict[str, Any]] = dc_field(default_factory=list)
    erp_snapshot: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    passed: bool
    violations: List[str] = dc_field(default_factory=list)
    fallback_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
