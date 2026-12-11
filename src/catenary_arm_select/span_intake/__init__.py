"""Line-section candidate micro-batch intake and slicing."""

from .contracts import (
    ArmCandidate,
    FEATURE_FIELDS,
    IntakeSummary,
    IntakeValidationError,
    MicroSlice,
    SENTINEL_GAUGE_VALUES,
    SpanWindowPolicy,
    VALID_BATCH_MODES,
)
from .service import SpanIntakeService

__all__ = [
    "ArmCandidate",
    "FEATURE_FIELDS",
    "IntakeSummary",
    "IntakeValidationError",
    "MicroSlice",
    "SENTINEL_GAUGE_VALUES",
    "SpanIntakeService",
    "SpanWindowPolicy",
    "VALID_BATCH_MODES",
]
