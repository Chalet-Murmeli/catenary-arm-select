"""Overload and clearance-violating fitting guard with railway safety arbitration."""

from .contracts import (
    CantileverEnvelope,
    GuardDecision,
    GuardReport,
)
from .service import CantileverGuardService

__all__ = [
    "CantileverEnvelope",
    "CantileverGuardService",
    "GuardDecision",
    "GuardReport",
]
