"""Data contracts for high-speed rail catenary cantilever arm candidate intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FEATURE_FIELDS: tuple[str, ...] = (
    "design_speed_kmh",
    "span_length_m",
    "wind_load_kn",
    "ice_thickness_mm",
    "stagger_mm",
    "tension_kn",
)

SENTINEL_GAUGE_VALUES: frozenset[float] = frozenset((-999.0, -9999.0, 99999.0))
VALID_BATCH_MODES: tuple[str, ...] = ("single", "micro_batch", "full_section", "shuffled", "sharded")
PLACEHOLDER_SKU_PREFIXES: tuple[str, ...] = ("PAD-", "PLACEHOLDER", "DUMMY-SLOT")


class IntakeValidationError(ValueError):
    """Raised when an arm candidate payload violates structural intake rules."""


@dataclass(frozen=True)
class ArmCandidate:
    """Single cantilever hardware model candidate for a railway span query."""

    span_query_id: str
    fitting_sku: str
    section_id: str
    design_speed_kmh: float
    span_length_m: float
    wind_load_kn: float
    ice_thickness_mm: float
    stagger_mm: float
    tension_kn: float
    suitability_score: float
    section_weight: float = 1.0
    is_placeholder_sku: bool = False
    survey_ts: int = 1735689600

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.span_query_id, self.fitting_sku, int(self.survey_ts), self.section_id)

    def feature_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (
            float(self.design_speed_kmh),
            float(self.span_length_m),
            float(self.wind_load_kn),
            float(self.ice_thickness_mm),
            float(self.stagger_mm),
            float(self.tension_kn),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArmCandidate:
        required = ("span_query_id", "fitting_sku", *FEATURE_FIELDS, "suitability_score")
        missing = [field for field in required if field not in payload]
        if missing:
            raise IntakeValidationError(f"missing required candidate fields: {', '.join(missing)}")
        return cls(
            span_query_id=str(payload["span_query_id"]).strip(),
            fitting_sku=str(payload["fitting_sku"]).strip(),
            section_id=str(payload.get("section_id", "SEC-01")).strip() or "SEC-01",
            design_speed_kmh=float(payload["design_speed_kmh"]),
            span_length_m=float(payload["span_length_m"]),
            wind_load_kn=float(payload["wind_load_kn"]),
            ice_thickness_mm=float(payload["ice_thickness_mm"]),
            stagger_mm=float(payload["stagger_mm"]),
            tension_kn=float(payload["tension_kn"]),
            suitability_score=float(payload["suitability_score"]),
            section_weight=float(payload.get("section_weight", 1.0)),
            is_placeholder_sku=bool(payload.get("is_placeholder_sku", False)),
            survey_ts=int(payload.get("survey_ts", 1735689600)),
        )


@dataclass(frozen=True)
class SpanWindowPolicy:
    """Survey-window cutoff and section admission policy."""

    cutoff_ts: int | None = None
    max_late_sec: int = 86400
    allowed_sections: tuple[str, ...] = ()
    drop_negative_weight: bool = True


@dataclass(frozen=True)
class MicroSlice:
    """Deterministic micro-batch slice produced for downstream reduction."""

    slice_index: int
    mode: str
    shard_key: str
    candidates: tuple[ArmCandidate, ...]


@dataclass(frozen=True)
class IntakeSummary:
    """Telemetry summary produced by candidate intake."""

    total_received: int
    accepted_count: int
    placeholder_count: int
    expired_count: int
    section_filtered_count: int
    slice_count: int
    batch_digest: str
