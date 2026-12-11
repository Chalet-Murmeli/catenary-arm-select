"""Data contracts for high-speed rail cantilever load & clearance safety arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CantileverEnvelope:
    """Railway engineering safety limits for overhead catenary cantilever arms."""

    max_wind_load_kn: float = 6.5
    max_ice_thickness_mm: float = 25.0
    max_abs_stagger_mm: float = 400.0
    min_tension_kn: float = 15.0
    max_tension_kn: float = 42.0
    max_bending_index: float = 420.0
    mad_z_threshold: float = 3.5
    downweight_factor: float = 0.25
    max_sentinel_dims_allowed: int = 1


@dataclass(frozen=True)
class GuardDecision:
    """Safety arbitration verdict for a single cantilever hardware candidate."""

    canonical_key: tuple[str, str, int, str]
    span_query_id: str
    fitting_sku: str
    section_id: str
    action: str  # "ACCEPT" | "DOWNWEIGHT" | "QUARANTINE" | "PLACEHOLDER"
    weight_factor: float
    violation_kind: str
    metric_value: float
    threshold_value: float
    is_eligible_for_ranking: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_query_id": self.span_query_id,
            "fitting_sku": self.fitting_sku,
            "section_id": self.section_id,
            "action": self.action,
            "weight_factor": self.weight_factor,
            "violation_kind": self.violation_kind,
            "metric_value": self.metric_value,
            "threshold_value": self.threshold_value,
            "is_eligible_for_ranking": self.is_eligible_for_ranking,
        }


@dataclass(frozen=True)
class GuardReport:
    """Batch-level arbitration summary and weight-factor lookup table."""

    decisions: tuple[GuardDecision, ...]
    weight_factors: dict[tuple[str, str, int, str], float]
    quarantined_keys: frozenset[tuple[str, str, int, str]]
    accepted_count: int
    downweighted_count: int
    quarantined_count: int
    placeholder_count: int

    @property
    def quarantine_ratio(self) -> float:
        active = self.accepted_count + self.downweighted_count + self.quarantined_count
        if active == 0:
            return 0.0
        return self.quarantined_count / float(active)
