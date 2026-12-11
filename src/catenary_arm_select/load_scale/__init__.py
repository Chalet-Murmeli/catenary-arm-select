"""Shift-invariant feature scaling, gauge sentinel isolation, and zero-variance guards."""

from .contracts import (
    DEFAULT_SCALE_FLOOR,
    ScaleCalibration,
    ScaledArmFeature,
    ScalingSummary,
)
from .service import LoadScaleService

__all__ = [
    "DEFAULT_SCALE_FLOOR",
    "LoadScaleService",
    "ScaleCalibration",
    "ScaledArmFeature",
    "ScalingSummary",
]
