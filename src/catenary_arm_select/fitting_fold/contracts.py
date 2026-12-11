"""Data contracts for deterministic exact-precision cantilever feature & gradient folding."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from catenary_arm_select.span_intake.contracts import FEATURE_FIELDS


@dataclass(frozen=True)
class FeatureFoldState:
    """Exact dyadic-rational accumulator for weighted feature moments across shards."""

    dim_count: int
    weighted_sums: tuple[Fraction, ...]
    weighted_sq_sums: tuple[Fraction, ...]
    total_weight: Fraction
    valid_count: int
    placeholder_skipped: int

    @classmethod
    def empty(cls, dim_count: int = len(FEATURE_FIELDS)) -> FeatureFoldState:
        zeros = tuple(Fraction(0) for _ in range(dim_count))
        return cls(
            dim_count=dim_count,
            weighted_sums=zeros,
            weighted_sq_sums=zeros,
            total_weight=Fraction(0),
            valid_count=0,
            placeholder_skipped=0,
        )


@dataclass(frozen=True)
class GradientFoldState:
    """Exact dyadic-rational accumulator for ranking gradient reduction across slices/shards."""

    dim_count: int
    grad_w_num: tuple[Fraction, ...]
    grad_b_num: Fraction
    loss_num: Fraction
    total_weight: Fraction
    valid_count: int
    placeholder_skipped: int
    quarantined_skipped: int

    @classmethod
    def empty(cls, dim_count: int = len(FEATURE_FIELDS)) -> GradientFoldState:
        return cls(dim_count, tuple(Fraction(0) for _ in range(dim_count)), Fraction(0), Fraction(0), Fraction(0), 0, 0, 0)

    def to_serializable(self) -> dict[str, Any]:
        return {
            "dim_count": self.dim_count,
            "grad_w_num": [[g.numerator, g.denominator] for g in self.grad_w_num],
            "grad_b_num": [self.grad_b_num.numerator, self.grad_b_num.denominator],
            "loss_num": [self.loss_num.numerator, self.loss_num.denominator],
            "total_weight": [self.total_weight.numerator, self.total_weight.denominator],
            "valid_count": self.valid_count,
            "placeholder_skipped": self.placeholder_skipped,
            "quarantined_skipped": self.quarantined_skipped,
        }


@dataclass(frozen=True)
class FoldReductionResult:
    """Finalized weighted feature mean and variance reduced from exact accumulators."""

    weighted_means: tuple[float, ...]
    weighted_variances: tuple[float, ...]
    total_weight: float
    valid_count: int
    placeholder_skipped: int


@dataclass(frozen=True)
class ReducedGradient:
    """Finalized batch-invariant ranking gradient and loss metrics."""

    grad_weights: tuple[float, ...]
    grad_bias: float
    mean_loss: float
    total_weight: float
    valid_count: int
    placeholder_skipped: int
    quarantined_skipped: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "grad_weights": list(self.grad_weights),
            "grad_bias": self.grad_bias,
            "mean_loss": self.mean_loss,
            "total_weight": self.total_weight,
            "valid_count": self.valid_count,
            "placeholder_skipped": self.placeholder_skipped,
            "quarantined_skipped": self.quarantined_skipped,
        }
