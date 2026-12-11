"""Batch-invariant gradient accumulation, post-reduction clipping, and Top-K SKU ranking."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from catenary_arm_select.cantilever_guard.contracts import GuardReport
from catenary_arm_select.fitting_fold.contracts import GradientFoldState, ReducedGradient
from catenary_arm_select.fitting_fold.service import FittingFoldService
from catenary_arm_select.load_scale.contracts import ScaledArmFeature

from .contracts import (
    RankedFitting,
    ScorerConfig,
    ScorerState,
    StepUpdateResult,
)


class ArmScorerService:
    """Executes batch-invariant ranking updates and deterministic Top-K SKU selection."""

    def __init__(self, fold_service: FittingFoldService | None = None) -> None:
        self._fold = fold_service or FittingFoldService()

    def accumulate_slices(
        self,
        scaled_slices: Iterable[Sequence[ScaledArmFeature]],
        state: ScorerState,
        guard_report: GuardReport | None = None,
        regularization_l2: float = 0.01,
    ) -> ReducedGradient:
        """Fold per-slice exact gradients and merge before any norm clipping."""
        guard_factors = guard_report.weight_factors if guard_report is not None else None
        partial_states: list[GradientFoldState] = []
        for slc in scaled_slices:
            part = self._fold.fold_gradient_slice(
                scaled_items=slc,
                weights=state.weights,
                bias=state.bias,
                guard_factors=guard_factors,
            )
            partial_states.append(part)

        merged = self._fold.merge_gradient_states(partial_states)
        return self._fold.finalize_gradient_state(
            state=merged,
            weights=state.weights,
            regularization_l2=regularization_l2,
        )

    @staticmethod
    def clip_gradient(
        reduced_gradient: ReducedGradient,
        clip_norm: float,
    ) -> tuple[tuple[float, ...], float, float, float, bool]:
        """Clip the full-step reduced gradient by global L2 norm."""
        components = list(reduced_gradient.grad_weights) + [reduced_gradient.grad_bias]
        raw_norm = math.sqrt(math.fsum(g * g for g in components))
        if clip_norm <= 0.0 or raw_norm <= clip_norm or raw_norm == 0.0:
            return (
                reduced_gradient.grad_weights,
                reduced_gradient.grad_bias,
                raw_norm,
                raw_norm,
                False,
            )

        scale = clip_norm / raw_norm
        clipped_w = tuple(g * scale for g in reduced_gradient.grad_weights)
        clipped_b = reduced_gradient.grad_bias * scale
        eff_norm = math.sqrt(math.fsum(g * g for g in list(clipped_w) + [clipped_b]))
        return clipped_w, clipped_b, raw_norm, eff_norm, True

    def apply_step_update(
        self,
        state: ScorerState,
        reduced_gradient: ReducedGradient,
        config: ScorerConfig | None = None,
    ) -> StepUpdateResult:
        """Apply post-reduction clipping and step-decay parameter update."""
        cfg = config or ScorerConfig()
        if reduced_gradient.valid_count == 0 or reduced_gradient.total_weight <= 0.0:
            zeros = (0.0,) * len(state.weights)
            return StepUpdateResult(
                previous_state=state,
                updated_state=state,
                reduced_gradient=reduced_gradient,
                clipped_grad_weights=zeros,
                clipped_grad_bias=0.0,
                raw_grad_norm=0.0,
                effective_grad_norm=0.0,
                was_clipped=False,
                effective_lr=cfg.step_rate / (1.0 + cfg.decay_factor * state.step_index),
                delta_weights=zeros,
                delta_bias=0.0,
            )

        clipped_w, clipped_b, raw_norm, eff_norm, was_clipped = self.clip_gradient(
            reduced_gradient, cfg.clip_norm
        )
        effective_lr = cfg.step_rate / (1.0 + cfg.decay_factor * max(0, state.step_index))

        delta_w: list[float] = []
        new_w: list[float] = []
        for idx, w_val in enumerate(state.weights):
            dw = float(-Fraction(effective_lr) * Fraction(clipped_w[idx]))
            updated = float(Fraction(w_val) + Fraction(dw))
            delta_w.append(dw)
            new_w.append(updated)

        delta_b = float(-Fraction(effective_lr) * Fraction(clipped_b))
        new_b = float(Fraction(state.bias) + Fraction(delta_b))

        updated_state = ScorerState(
            weights=tuple(new_w),
            bias=new_b,
            step_index=state.step_index + 1,
        )
        return StepUpdateResult(
            previous_state=state,
            updated_state=updated_state,
            reduced_gradient=reduced_gradient,
            clipped_grad_weights=clipped_w,
            clipped_grad_bias=clipped_b,
            raw_grad_norm=raw_norm,
            effective_grad_norm=eff_norm,
            was_clipped=was_clipped,
            effective_lr=effective_lr,
            delta_weights=tuple(delta_w),
            delta_bias=delta_b,
        )

    def run_step(
        self,
        scaled_slices: Iterable[Sequence[ScaledArmFeature]],
        state: ScorerState,
        guard_report: GuardReport | None = None,
        config: ScorerConfig | None = None,
    ) -> StepUpdateResult:
        """Convenience wrapper executing exact slice accumulation followed by clipped update."""
        cfg = config or ScorerConfig()
        reduced = self.accumulate_slices(
            scaled_slices=scaled_slices,
            state=state,
            guard_report=guard_report,
            regularization_l2=cfg.regularization_l2,
        )
        return self.apply_step_update(state=state, reduced_gradient=reduced, config=cfg)

    def predict_single(
        self,
        scaled_item: ScaledArmFeature,
        state: ScorerState,
        penalty: float = 1.0,
    ) -> float:
        """Compute exact dot-product ranking score for one scaled arm candidate."""
        acc = Fraction(state.bias)
        for w_val, f_val in zip(state.weights, scaled_item.features):
            acc += Fraction(w_val) * Fraction(f_val)
        return float(acc * Fraction(penalty))

    def score_candidates(
        self,
        scaled_items: Iterable[ScaledArmFeature],
        state: ScorerState,
        guard_report: GuardReport | None = None,
        top_k: int = 3,
        config: ScorerConfig | None = None,
    ) -> dict[str, list[RankedFitting]]:
        """Rank eligible cantilever SKUs per span_query_id with deterministic tie-breaking."""
        cfg = config or ScorerConfig()
        decision_map = (
            {d.canonical_key: d for d in guard_report.decisions}
            if guard_report is not None
            else {}
        )
        quarantined = guard_report.quarantined_keys if guard_report is not None else frozenset()

        grouped: dict[str, list[tuple[float, str, str, int, float, str, float]]] = {}
        for item in scaled_items:
            cand = item.candidate
            key = item.canonical_key()
            if not item.valid_mask or cand.is_placeholder_sku or item.effective_weight <= 0.0:
                continue
            if key in quarantined:
                continue

            decision = decision_map.get(key)
            action = decision.action if decision is not None else "ACCEPT"
            penalty = cfg.downweight_score_penalty if action == "DOWNWEIGHT" else 1.0
            raw_score = self.predict_single(item, state, penalty=penalty)
            stable_key_score = round(raw_score, cfg.tie_precision_digits)
            grouped.setdefault(cand.span_query_id, []).append(
                (
                    -stable_key_score,
                    cand.fitting_sku,
                    cand.section_id,
                    cand.survey_ts,
                    raw_score,
                    action,
                    penalty,
                )
            )

        rankings: dict[str, list[RankedFitting]] = {}
        limit = max(1, int(top_k))
        for query_id in sorted(grouped):
            rows = sorted(grouped[query_id], key=lambda r: (r[0], r[1], r[2], r[3]))
            ranked_list: list[RankedFitting] = []
            for rank_idx, row in enumerate(rows[:limit], start=1):
                ranked_list.append(
                    RankedFitting(
                        rank=rank_idx,
                        span_query_id=query_id,
                        fitting_sku=row[1],
                        section_id=row[2],
                        predicted_score=row[4],
                        guard_action=row[5],
                        guard_penalty=row[6],
                    )
                )
            rankings[query_id] = ranked_list

        return rankings
