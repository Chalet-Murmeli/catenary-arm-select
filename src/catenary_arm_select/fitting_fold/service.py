"""Exact dyadic-rational feature and gradient reducer guaranteeing 5-mode bit parity."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from catenary_arm_select.load_scale.contracts import ScaledArmFeature
from catenary_arm_select.span_intake.contracts import FEATURE_FIELDS

from .contracts import (
    FeatureFoldState,
    FoldReductionResult,
    GradientFoldState,
    ReducedGradient,
)


def _exact_float(value: float) -> Fraction:
    if not math.isfinite(value):
        return Fraction(0)
    return Fraction(float(value))


def _canonical_sort(items: Iterable[ScaledArmFeature]) -> list[ScaledArmFeature]:
    return sorted(items, key=lambda item: item.canonical_key())


class FittingFoldService:
    """Associative, commutative reducer for cantilever arm features and ranking gradients."""

    def __init__(self, dim_count: int = len(FEATURE_FIELDS)) -> None:
        self._dim_count = int(dim_count)

    @property
    def dim_count(self) -> int:
        return self._dim_count

    def fold_feature_slice(self, scaled_items: Iterable[ScaledArmFeature]) -> FeatureFoldState:
        """Accumulate weighted feature sums and second moments over one slice."""
        ordered = _canonical_sort(scaled_items)
        sums = [Fraction(0) for _ in range(self._dim_count)]
        sq_sums = [Fraction(0) for _ in range(self._dim_count)]
        total_w = Fraction(0)
        valid_count = 0
        placeholder_skipped = 0

        for item in ordered:
            if not item.valid_mask or item.candidate.is_placeholder_sku or item.effective_weight <= 0.0:
                placeholder_skipped += 1
                continue
            w = _exact_float(item.effective_weight)
            total_w += w
            valid_count += 1
            for dim in range(self._dim_count):
                fv = _exact_float(item.features[dim])
                sums[dim] += w * fv
                sq_sums[dim] += w * fv * fv

        return FeatureFoldState(
            dim_count=self._dim_count,
            weighted_sums=tuple(sums),
            weighted_sq_sums=tuple(sq_sums),
            total_weight=total_w,
            valid_count=valid_count,
            placeholder_skipped=placeholder_skipped,
        )

    def merge_feature_states(self, states: Iterable[FeatureFoldState]) -> FeatureFoldState:
        """Merge shard/micro-batch feature states in an order-independent manner."""
        sums = [Fraction(0) for _ in range(self._dim_count)]
        sq_sums = [Fraction(0) for _ in range(self._dim_count)]
        total_w = Fraction(0)
        valid_count = 0
        placeholder_skipped = 0

        for state in states:
            if state.dim_count != self._dim_count:
                raise ValueError(f"dimension mismatch: expected {self._dim_count}, got {state.dim_count}")
            total_w += state.total_weight
            valid_count += state.valid_count
            placeholder_skipped += state.placeholder_skipped
            for dim in range(self._dim_count):
                sums[dim] += state.weighted_sums[dim]
                sq_sums[dim] += state.weighted_sq_sums[dim]

        return FeatureFoldState(
            dim_count=self._dim_count,
            weighted_sums=tuple(sums),
            weighted_sq_sums=tuple(sq_sums),
            total_weight=total_w,
            valid_count=valid_count,
            placeholder_skipped=placeholder_skipped,
        )

    def finalize_feature_state(self, state: FeatureFoldState) -> FoldReductionResult:
        if state.total_weight == 0:
            zeros = (0.0,) * self._dim_count
            return FoldReductionResult(
                weighted_means=zeros,
                weighted_variances=zeros,
                total_weight=0.0,
                valid_count=state.valid_count,
                placeholder_skipped=state.placeholder_skipped,
            )

        means: list[float] = []
        variances: list[float] = []
        for dim in range(self._dim_count):
            mean_exact = state.weighted_sums[dim] / state.total_weight
            second_moment = state.weighted_sq_sums[dim] / state.total_weight
            var_exact = second_moment - mean_exact * mean_exact
            means.append(float(mean_exact))
            variances.append(float(var_exact) if var_exact > 0 else 0.0)

        return FoldReductionResult(
            weighted_means=tuple(means),
            weighted_variances=tuple(variances),
            total_weight=float(state.total_weight),
            valid_count=state.valid_count,
            placeholder_skipped=state.placeholder_skipped,
        )

    def fold_gradient_slice(
        self,
        scaled_items: Iterable[ScaledArmFeature],
        weights: Sequence[float],
        bias: float,
        guard_factors: Mapping[tuple[str, str, int, str], float] | None = None,
    ) -> GradientFoldState:
        """Compute exact weighted ranking loss gradients for one slice without early clipping."""
        if len(weights) != self._dim_count:
            raise ValueError(f"weights length {len(weights)} != dim_count {self._dim_count}")

        ordered = _canonical_sort(scaled_items)
        exact_w = tuple(_exact_float(w) for w in weights)
        exact_b = _exact_float(bias)
        grad_w_acc = [Fraction(0) for _ in range(self._dim_count)]
        grad_b_acc = Fraction(0)
        loss_acc = Fraction(0)
        total_weight = Fraction(0)
        valid_count = 0
        placeholder_skipped = 0
        quarantined_skipped = 0

        for item in ordered:
            if not item.valid_mask or item.candidate.is_placeholder_sku or item.effective_weight <= 0.0:
                placeholder_skipped += 1
                continue

            g_factor = 1.0
            if guard_factors is not None:
                g_factor = float(guard_factors.get(item.canonical_key(), 1.0))
            if g_factor <= 0.0:
                quarantined_skipped += 1
                continue

            eff_w = _exact_float(item.effective_weight) * _exact_float(g_factor)
            exact_feats = tuple(_exact_float(f) for f in item.features)
            pred = exact_b
            for dim in range(self._dim_count):
                pred += exact_w[dim] * exact_feats[dim]

            target = _exact_float(item.candidate.suitability_score)
            residual = pred - target

            loss_acc += eff_w * residual * residual
            grad_b_acc += Fraction(2) * eff_w * residual
            for dim in range(self._dim_count):
                grad_w_acc[dim] += Fraction(2) * eff_w * residual * exact_feats[dim]

            total_weight += eff_w
            valid_count += 1

        return GradientFoldState(
            dim_count=self._dim_count,
            grad_w_num=tuple(grad_w_acc),
            grad_b_num=grad_b_acc,
            loss_num=loss_acc,
            total_weight=total_weight,
            valid_count=valid_count,
            placeholder_skipped=placeholder_skipped,
            quarantined_skipped=quarantined_skipped,
        )

    def merge_gradient_states(self, states: Iterable[GradientFoldState]) -> GradientFoldState:
        """Exact associative merge of micro-batch or section-sharded gradient accumulators."""
        grad_w_acc = [Fraction(0) for _ in range(self._dim_count)]
        grad_b_acc = Fraction(0)
        loss_acc = Fraction(0)
        total_weight = Fraction(0)
        valid_count = 0
        placeholder_skipped = 0
        quarantined_skipped = 0

        for state in states:
            if state.dim_count != self._dim_count:
                raise ValueError(f"dimension mismatch: expected {self._dim_count}, got {state.dim_count}")
            for dim in range(self._dim_count):
                grad_w_acc[dim] += state.grad_w_num[dim]
            grad_b_acc += state.grad_b_num
            loss_acc += state.loss_num
            total_weight += state.total_weight
            valid_count += state.valid_count
            placeholder_skipped += state.placeholder_skipped
            quarantined_skipped += state.quarantined_skipped

        return GradientFoldState(
            dim_count=self._dim_count,
            grad_w_num=tuple(grad_w_acc),
            grad_b_num=grad_b_acc,
            loss_num=loss_acc,
            total_weight=total_weight,
            valid_count=valid_count,
            placeholder_skipped=placeholder_skipped,
            quarantined_skipped=quarantined_skipped,
        )

    def finalize_gradient_state(
        self,
        state: GradientFoldState,
        weights: Sequence[float],
        regularization_l2: float = 0.0,
    ) -> ReducedGradient:
        """Normalize merged gradient sums by total effective weight and add L2 penalty."""
        if state.total_weight == 0:
            return ReducedGradient(
                grad_weights=(0.0,) * self._dim_count,
                grad_bias=0.0,
                mean_loss=0.0,
                total_weight=0.0,
                valid_count=state.valid_count,
                placeholder_skipped=state.placeholder_skipped,
                quarantined_skipped=state.quarantined_skipped,
            )

        l2_exact = _exact_float(regularization_l2)
        grad_w: list[float] = []
        for dim in range(self._dim_count):
            base_g = state.grad_w_num[dim] / state.total_weight
            reg_term = Fraction(2) * l2_exact * _exact_float(weights[dim])
            grad_w.append(float(base_g + reg_term))

        grad_b = float(state.grad_b_num / state.total_weight)
        mean_loss = float(state.loss_num / state.total_weight)

        return ReducedGradient(
            grad_weights=tuple(grad_w),
            grad_bias=grad_b,
            mean_loss=mean_loss,
            total_weight=float(state.total_weight),
            valid_count=state.valid_count,
            placeholder_skipped=state.placeholder_skipped,
            quarantined_skipped=state.quarantined_skipped,
        )
