"""Shift-invariant scaling with gauge sentinel isolation and zero-variance protection."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from catenary_arm_select.line_ledger.contracts import SelectionRuleVersion
from catenary_arm_select.line_ledger.service import LineLedgerService
from catenary_arm_select.span_intake.contracts import (
    ArmCandidate,
    FEATURE_FIELDS,
    SENTINEL_GAUGE_VALUES,
)

from .contracts import (
    DEFAULT_SCALE_FLOOR,
    ScaleCalibration,
    ScaledArmFeature,
    ScalingSummary,
)


def _is_gauge_sentinel(value: float) -> bool:
    if not math.isfinite(value):
        return True
    return value in SENTINEL_GAUGE_VALUES


class LoadScaleService:
    """Computes shift-invariant statistics and scales catenary cantilever features."""

    def __init__(self, scale_floor: float = DEFAULT_SCALE_FLOOR) -> None:
        self._scale_floor = float(scale_floor)

    @property
    def scale_floor(self) -> float:
        return self._scale_floor

    def fit_shift_invariant_stats(
        self,
        candidates: Iterable[ArmCandidate],
        rule_version: str = "adaptive",
    ) -> ScaleCalibration:
        """Fit exact shifted mean/std while ignoring placeholders and gauge sentinels."""
        active = sorted(
            (c for c in candidates if not c.is_placeholder_sku and c.section_weight > 0.0),
            key=lambda c: c.canonical_key(),
        )
        dim_count = len(FEATURE_FIELDS)
        offsets: list[float] = []
        scales: list[float] = []
        zero_var_dims: list[bool] = []
        sentinel_counts: list[int] = []

        for dim in range(dim_count):
            valid_vals: list[float] = []
            sentinels = 0
            for cand in active:
                val = cand.feature_tuple()[dim]
                if _is_gauge_sentinel(val):
                    sentinels += 1
                else:
                    valid_vals.append(float(val))
            sentinel_counts.append(sentinels)

            if not valid_vals:
                offsets.append(0.0)
                scales.append(1.0)
                zero_var_dims.append(True)
                continue

            # Shift all values around a canonical anchor in exact rational arithmetic
            # to eliminate catastrophic cancellation under large constant offsets.
            anchor = Fraction(valid_vals[0])
            shifted = [Fraction(v) - anchor for v in valid_vals]
            n_exact = Fraction(len(shifted))
            mean_shift = sum(shifted, Fraction(0)) / n_exact
            exact_mean = anchor + mean_shift

            sq_sum = sum((d - mean_shift) * (d - mean_shift) for d in shifted)
            variance = float(sq_sum / n_exact)
            std_dev = math.sqrt(max(0.0, variance))

            if std_dev < self._scale_floor:
                offsets.append(float(exact_mean))
                scales.append(1.0)
                zero_var_dims.append(True)
            else:
                offsets.append(float(exact_mean))
                scales.append(std_dev)
                zero_var_dims.append(False)

        return ScaleCalibration(
            rule_version=rule_version,
            offsets=tuple(offsets),
            scales=tuple(scales),
            zero_variance_dims=tuple(zero_var_dims),
            sentinel_counts=tuple(sentinel_counts),
            valid_sample_count=len(active),
            scale_floor=self._scale_floor,
        )

    def calibration_from_rule(self, rule: SelectionRuleVersion) -> ScaleCalibration:
        """Build a version-pinned calibration directly from an active ledger rule."""
        dim_count = len(FEATURE_FIELDS)
        offsets = tuple(float(v) for v in rule.feature_offsets)
        scales: list[float] = []
        zero_var: list[bool] = []
        for idx in range(dim_count):
            raw_scale = float(rule.feature_scales[idx])
            if not math.isfinite(raw_scale) or abs(raw_scale) < self._scale_floor:
                scales.append(1.0)
                zero_var.append(True)
            else:
                scales.append(abs(raw_scale))
                zero_var.append(False)
        return ScaleCalibration(
            rule_version=rule.rule_version,
            offsets=offsets,
            scales=tuple(scales),
            zero_variance_dims=tuple(zero_var),
            sentinel_counts=(0,) * dim_count,
            valid_sample_count=0,
            scale_floor=self._scale_floor,
        )

    def scale_candidate(
        self,
        candidate: ArmCandidate,
        calibration: ScaleCalibration,
    ) -> ScaledArmFeature:
        """Transform one candidate; placeholders map to exact zero vectors."""
        dim_count = len(FEATURE_FIELDS)
        if candidate.is_placeholder_sku or candidate.section_weight <= 0.0:
            return ScaledArmFeature(
                candidate=candidate,
                features=(0.0,) * dim_count,
                valid_mask=False,
                effective_weight=0.0,
                sentinel_dims=(),
                rule_version=calibration.rule_version,
            )

        raw_feats = candidate.feature_tuple()
        scaled: list[float] = []
        sentinel_dims: list[int] = []
        for dim in range(dim_count):
            val = raw_feats[dim]
            if _is_gauge_sentinel(val):
                sentinel_dims.append(dim)
                scaled.append(0.0)
            elif calibration.zero_variance_dims[dim] or calibration.scales[dim] < calibration.scale_floor:
                scaled.append(0.0)
            else:
                diff = Fraction(float(val)) - Fraction(float(calibration.offsets[dim]))
                norm_val = float(diff / Fraction(float(calibration.scales[dim])))
                scaled.append(norm_val)

        return ScaledArmFeature(
            candidate=candidate,
            features=tuple(scaled),
            valid_mask=True,
            effective_weight=float(candidate.section_weight),
            sentinel_dims=tuple(sentinel_dims),
            rule_version=calibration.rule_version,
        )

    def transform_batch(
        self,
        candidates: Sequence[ArmCandidate],
        calibration: ScaleCalibration,
    ) -> tuple[list[ScaledArmFeature], ScalingSummary]:
        scaled_rows = [self.scale_candidate(c, calibration) for c in candidates]
        placeholder_masked = sum(1 for row in scaled_rows if not row.valid_mask)
        sentinel_isolated = sum(len(row.sentinel_dims) for row in scaled_rows)
        zero_var_cnt = sum(1 for flag in calibration.zero_variance_dims if flag)
        summary = ScalingSummary(
            rule_version=calibration.rule_version,
            total_candidates=len(scaled_rows),
            active_candidates=len(scaled_rows) - placeholder_masked,
            placeholder_masked=placeholder_masked,
            sentinel_fields_isolated=sentinel_isolated,
            zero_variance_feature_count=zero_var_cnt,
        )
        return scaled_rows, summary

    def scale_with_active_rule(
        self,
        candidates: Sequence[ArmCandidate],
        ledger: LineLedgerService,
    ) -> tuple[list[ScaledArmFeature], ScaleCalibration, ScalingSummary]:
        """Load the currently active rule from ledger and apply pinned scaling."""
        rule = ledger.get_active_rule()
        calibration = self.calibration_from_rule(rule)
        scaled_rows, summary = self.transform_batch(candidates, calibration)
        return scaled_rows, calibration, summary
