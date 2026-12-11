"""Data contracts and exceptions for the SQLite WAL catenary selection ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class LedgerError(RuntimeError):
    """Base error for persistence ledger failures."""


class OptimisticLockConflict(LedgerError):
    """Raised when a commit targets a stale rule version or lock revision."""


class IdempotencyConflict(LedgerError):
    """Raised when a duplicate commit_key carries a different batch digest."""


@dataclass(frozen=True)
class SelectionRuleVersion:
    """Versioned feature scaling and optimization rule pinned to a rail corridor."""

    rule_version: str
    line_corridor: str
    feature_offsets: tuple[float, ...]
    feature_scales: tuple[float, ...]
    regularization_l2: float
    clip_norm: float
    step_rate: float
    decay_factor: float
    status: str
    created_ts: int
    lock_revision: int
    parent_version: str | None = None
    version_order: int = 1

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["feature_offsets"] = list(self.feature_offsets)
        data["feature_scales"] = list(self.feature_scales)
        return data


@dataclass(frozen=True)
class ScorerCheckpoint:
    """Persisted ranking scorer state bound to a specific selection rule version."""

    checkpoint_id: str
    rule_version: str
    commit_seq: int
    weights: tuple[float, ...]
    bias: float
    grad_norm: float
    effective_count: int
    weight_sum: float
    state_hash: str
    created_ts: int
    is_active: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class SectionCommitRecord:
    """Idempotent section commit journal row supporting retraction and rollback."""

    commit_key: str
    section_id: str
    rule_version: str
    batch_digest: str
    candidate_count: int
    valid_count: int
    status: str
    delta_weights: tuple[float, ...]
    delta_bias: float
    committed_ts: int
    retracted_ts: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["delta_weights"] = list(self.delta_weights)
        return data


@dataclass(frozen=True)
class BlockedFittingRecord:
    """Audited overload or clearance-violating fitting quarantine/downweight event."""

    block_id: str
    span_query_id: str
    fitting_sku: str
    section_id: str
    rule_version: str
    violation_kind: str
    action: str
    penalty_factor: float
    metric_value: float
    threshold_value: float
    recorded_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of atomically rolling back to a previous selection rule version."""

    restored_rule: SelectionRuleVersion
    restored_checkpoint: ScorerCheckpoint
    rolled_back_versions: tuple[str, ...]
    rolled_back_commits: int
    reason: str
