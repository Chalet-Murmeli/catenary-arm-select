"""High-speed railway overhead catenary cantilever arm hardware ranking engine."""

from .arm_scorer import ArmScorerService, RankedFitting, ScorerConfig, ScorerState
from .cantilever_guard import CantileverEnvelope, CantileverGuardService
from .fitting_fold import FittingFoldService
from .line_ledger import LineLedgerService
from .load_scale import LoadScaleService
from .select_audit import AuditThresholds, SelectAuditService
from .span_intake import ArmCandidate, SpanIntakeService
from .span_replay import SpanReplayService

__version__ = "1.0.0"

__all__ = [
    "ArmCandidate",
    "ArmScorerService",
    "AuditThresholds",
    "CantileverEnvelope",
    "CantileverGuardService",
    "FittingFoldService",
    "LineLedgerService",
    "LoadScaleService",
    "RankedFitting",
    "ScorerConfig",
    "ScorerState",
    "SelectAuditService",
    "SpanIntakeService",
    "SpanReplayService",
    "__version__",
]
