"""Cantilever safety envelope check and robust MAD outlier arbitration."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from catenary_arm_select.load_scale.contracts import ScaledArmFeature
from catenary_arm_select.span_intake.contracts import ArmCandidate, SENTINEL_GAUGE_VALUES

from .contracts import CantileverEnvelope, GuardDecision, GuardReport


def _is_valid_reading(value: float) -> bool:
    return math.isfinite(value) and value not in SENTINEL_GAUGE_VALUES


def _compute_median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class CantileverGuardService:
    """Enforces overhead catenary mechanical limits and robust outlier quarantine."""

    def __init__(self, envelope: CantileverEnvelope | None = None) -> None:
        self._envelope = envelope or CantileverEnvelope()

    @property
    def envelope(self) -> CantileverEnvelope:
        return self._envelope

    def compute_bending_index(self, candidate: ArmCandidate) -> float:
        """Estimate combined cantilever bending demand from span, wind, and ice."""
        span = candidate.span_length_m if _is_valid_reading(candidate.span_length_m) else 50.0
        wind = candidate.wind_load_kn if _is_valid_reading(candidate.wind_load_kn) else 0.0
        ice = candidate.ice_thickness_mm if _is_valid_reading(candidate.ice_thickness_mm) else 0.0
        return abs(span) * (max(0.0, wind) + 0.14 * max(0.0, ice))

    def check_physical_envelope(
        self,
        candidate: ArmCandidate,
        sentinel_count: int = 0,
    ) -> tuple[str, str, float, float]:
        """Return (action, violation_kind, metric_value, threshold_value) for hard limits."""
        env = self._envelope
        if sentinel_count > env.max_sentinel_dims_allowed:
            return (
                "QUARANTINE",
                "EXCESSIVE_GAUGE_SENTINELS",
                float(sentinel_count),
                float(env.max_sentinel_dims_allowed),
            )

        if _is_valid_reading(candidate.wind_load_kn) and candidate.wind_load_kn > env.max_wind_load_kn:
            return (
                "QUARANTINE",
                "WIND_LOAD_OVERLOAD",
                float(candidate.wind_load_kn),
                float(env.max_wind_load_kn),
            )

        if _is_valid_reading(candidate.ice_thickness_mm) and candidate.ice_thickness_mm > env.max_ice_thickness_mm:
            return (
                "QUARANTINE",
                "ICE_ACCRETION_OVERLOAD",
                float(candidate.ice_thickness_mm),
                float(env.max_ice_thickness_mm),
            )

        if _is_valid_reading(candidate.stagger_mm) and abs(candidate.stagger_mm) > env.max_abs_stagger_mm:
            return (
                "QUARANTINE",
                "STAGGER_CLEARANCE_VIOLATION",
                float(abs(candidate.stagger_mm)),
                float(env.max_abs_stagger_mm),
            )

        if _is_valid_reading(candidate.tension_kn):
            if candidate.tension_kn < env.min_tension_kn:
                return (
                    "QUARANTINE",
                    "TENSION_UNDERLOAD",
                    float(candidate.tension_kn),
                    float(env.min_tension_kn),
                )
            if candidate.tension_kn > env.max_tension_kn:
                return (
                    "QUARANTINE",
                    "TENSION_OVERLOAD",
                    float(candidate.tension_kn),
                    float(env.max_tension_kn),
                )

        bending = self.compute_bending_index(candidate)
        if bending > env.max_bending_index:
            return (
                "QUARANTINE",
                "COMBINED_BENDING_OVERLOAD",
                float(bending),
                float(env.max_bending_index),
            )

        return ("ACCEPT", "NONE", 0.0, 0.0)

    def _compute_mad_bounds(self, candidates: Sequence[ArmCandidate]) -> tuple[float, float]:
        if len(candidates) < 4:
            return 0.0, 0.0
        bending_vals = [self.compute_bending_index(c) for c in candidates]
        med = _compute_median(bending_vals)
        abs_devs = [abs(v - med) for v in bending_vals]
        mad = _compute_median(abs_devs)
        return med, mad

    def evaluate_batch(
        self,
        scaled_items: Iterable[ScaledArmFeature],
        enable_mad_filter: bool = True,
    ) -> GuardReport:
        """Evaluate every scaled candidate deterministically in canonical key order."""
        ordered = sorted(scaled_items, key=lambda item: item.canonical_key())
        hard_pass_candidates: list[ArmCandidate] = []
        preliminary: list[tuple[ScaledArmFeature, str, str, float, float]] = []

        for item in ordered:
            cand = item.candidate
            if not item.valid_mask or cand.is_placeholder_sku or item.effective_weight <= 0.0:
                preliminary.append((item, "PLACEHOLDER", "PLACEHOLDER_SLOT", 0.0, 0.0))
                continue
            action, kind, metric, threshold = self.check_physical_envelope(
                cand, sentinel_count=len(item.sentinel_dims)
            )
            preliminary.append((item, action, kind, metric, threshold))
            if action == "ACCEPT":
                hard_pass_candidates.append(cand)

        med_bend, mad_bend = (
            self._compute_mad_bounds(hard_pass_candidates) if enable_mad_filter else (0.0, 0.0)
        )
        mad_scale = 1.4826 * mad_bend

        decisions: list[GuardDecision] = []
        weight_factors: dict[tuple[str, str, int, str], float] = {}
        quarantined_keys: set[tuple[str, str, int, str]] = set()
        accepted_cnt = 0
        downweighted_cnt = 0
        quarantined_cnt = 0
        placeholder_cnt = 0

        for item, action, kind, metric, threshold in preliminary:
            cand = item.candidate
            key = item.canonical_key()

            if action == "PLACEHOLDER":
                placeholder_cnt += 1
                weight_factors[key] = 0.0
                decisions.append(
                    GuardDecision(
                        canonical_key=key,
                        span_query_id=cand.span_query_id,
                        fitting_sku=cand.fitting_sku,
                        section_id=cand.section_id,
                        action="PLACEHOLDER",
                        weight_factor=0.0,
                        violation_kind="PLACEHOLDER_SLOT",
                        metric_value=0.0,
                        threshold_value=0.0,
                        is_eligible_for_ranking=False,
                    )
                )
                continue

            if action == "QUARANTINE":
                quarantined_cnt += 1
                quarantined_keys.add(key)
                weight_factors[key] = 0.0
                decisions.append(
                    GuardDecision(
                        canonical_key=key,
                        span_query_id=cand.span_query_id,
                        fitting_sku=cand.fitting_sku,
                        section_id=cand.section_id,
                        action="QUARANTINE",
                        weight_factor=0.0,
                        violation_kind=kind,
                        metric_value=metric,
                        threshold_value=threshold,
                        is_eligible_for_ranking=False,
                    )
                )
                continue

            if enable_mad_filter and mad_scale > 1e-9:
                bending = self.compute_bending_index(cand)
                z_score = abs(bending - med_bend) / mad_scale
                if z_score > self._envelope.mad_z_threshold:
                    downweighted_cnt += 1
                    factor = float(self._envelope.downweight_factor)
                    weight_factors[key] = factor
                    decisions.append(
                        GuardDecision(
                            canonical_key=key,
                            span_query_id=cand.span_query_id,
                            fitting_sku=cand.fitting_sku,
                            section_id=cand.section_id,
                            action="DOWNWEIGHT",
                            weight_factor=factor,
                            violation_kind="MAD_BENDING_OUTLIER",
                            metric_value=round(z_score, 6),
                            threshold_value=float(self._envelope.mad_z_threshold),
                            is_eligible_for_ranking=True,
                        )
                    )
                    continue

            accepted_cnt += 1
            weight_factors[key] = 1.0
            decisions.append(
                GuardDecision(
                    canonical_key=key,
                    span_query_id=cand.span_query_id,
                    fitting_sku=cand.fitting_sku,
                    section_id=cand.section_id,
                    action="ACCEPT",
                    weight_factor=1.0,
                    violation_kind="NONE",
                    metric_value=0.0,
                    threshold_value=0.0,
                    is_eligible_for_ranking=True,
                )
            )

        return GuardReport(
            decisions=tuple(decisions),
            weight_factors=weight_factors,
            quarantined_keys=frozenset(quarantined_keys),
            accepted_count=accepted_cnt,
            downweighted_count=downweighted_cnt,
            quarantined_count=quarantined_cnt,
            placeholder_count=placeholder_cnt,
        )
