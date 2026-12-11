"""Deterministic exact-precision multi-section feature and gradient reduction."""

from .contracts import (
    FeatureFoldState,
    FoldReductionResult,
    GradientFoldState,
    ReducedGradient,
)
from .service import FittingFoldService

__all__ = [
    "FeatureFoldState",
    "FittingFoldService",
    "FoldReductionResult",
    "GradientFoldState",
    "ReducedGradient",
]
