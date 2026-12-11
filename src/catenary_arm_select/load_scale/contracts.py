"""Data contracts for shift-invariant catenary load feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from catenary_arm_select.span_intake.contracts import ArmCandidate

DEFAULT_SCALE_FLOOR: float = 1e-9


@dataclass(frozen=True)
class ScaleCalibration:
    """Shift-invariant centering offsets, scales, and zero-variance flags per feature."""

    rule_version: str
    offsets: tuple[float, ...]
    scales: tuple[float, ...]
    zero_variance_dims: tuple[bool, ...]
    sentinel_counts: tuple[int, ...]
    valid_sample_count: int
    scale_floor: float = DEFAULT_SCALE_FLOOR

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "offsets": list(self.offsets),
            "scales": list(self.scales),
            "zero_variance_dims": list(self.zero_variance_dims),
            "sentinel_counts": list(self.sentinel_counts),
            "valid_sample_count": self.valid_sample_count,
            "scale_floor": self.scale_floor,
        }


@dataclass(frozen=True)
class ScaledArmFeature:
    """Scaled feature vector bound to an arm candidate with explicit mask flags."""

    candidate: ArmCandidate
    features: tuple[float, ...]
    valid_mask: bool
    effective_weight: float
    sentinel_dims: tuple[int, ...]
    rule_version: str

    def canonical_key(self) -> tuple[str, str, int, str]:
        return self.candidate.canonical_key()

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_query_id": self.candidate.span_query_id,
            "fitting_sku": self.candidate.fitting_sku,
            "section_id": self.candidate.section_id,
            "features": list(self.features),
            "valid_mask": self.valid_mask,
            "effective_weight": self.effective_weight,
            "sentinel_dims": list(self.sentinel_dims),
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class ScalingSummary:
    """Telemetry produced after transforming a batch of candidates."""

    rule_version: str
    total_candidates: int
    active_candidates: int
    placeholder_masked: int
    sentinel_fields_isolated: int
    zero_variance_feature_count: int
