"""Data contracts for selection reconciliation, score drift, and anomalous section holds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from catenary_arm_select.arm_scorer.contracts import RankedFitting
from catenary_arm_select.span_intake.contracts import IntakeSummary


@dataclass(frozen=True)
class AuditThresholds:
    """Safety gates controlling when an anomalous section is held before checkpoint commit."""

    max_quarantine_ratio: float = 0.40
    max_score_drift: float = 2.50
    min_valid_candidates: int = 1


@dataclass(frozen=True)
class DriftMetrics:
    """Pre-commit vs post-commit ranking alignment and parameter movement telemetry."""

    max_abs_score_drift: float
    mean_abs_score_drift: float
    l2_weight_delta: float
    topk_overlap_ratio: float
    compared_queries: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_abs_score_drift": self.max_abs_score_drift,
            "mean_abs_score_drift": self.mean_abs_score_drift,
            "l2_weight_delta": self.l2_weight_delta,
            "topk_overlap_ratio": self.topk_overlap_ratio,
            "compared_queries": self.compared_queries,
        }


@dataclass(frozen=True)
class SelectionAuditOutcome:
    """End-to-end reconciled result for a section cantilever hardware selection commit."""

    audit_status: str  # "COMMITTED" | "IDEMPOTENT_REPLAY" | "HELD"
    hold_reason: str
    commit_key: str
    section_id: str
    rule_version: str
    lock_revision: int
    checkpoint_seq: int
    batch_digest: str
    weights: tuple[float, ...]
    bias: float
    grad_norm: float
    mean_loss: float
    intake_summary: IntakeSummary
    guard_quarantine_ratio: float
    blocked_count: int
    drift_metrics: DriftMetrics
    rankings: dict[str, list[RankedFitting]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_status": self.audit_status,
            "hold_reason": self.hold_reason,
            "commit_key": self.commit_key,
            "section_id": self.section_id,
            "rule_version": self.rule_version,
            "lock_revision": self.lock_revision,
            "checkpoint_seq": self.checkpoint_seq,
            "batch_digest": self.batch_digest,
            "weights": list(self.weights),
            "bias": self.bias,
            "grad_norm": self.grad_norm,
            "mean_loss": self.mean_loss,
            "intake": {
                "total_received": self.intake_summary.total_received,
                "accepted_count": self.intake_summary.accepted_count,
                "placeholder_count": self.intake_summary.placeholder_count,
                "expired_count": self.intake_summary.expired_count,
                "section_filtered_count": self.intake_summary.section_filtered_count,
                "slice_count": self.intake_summary.slice_count,
            },
            "guard_quarantine_ratio": self.guard_quarantine_ratio,
            "blocked_count": self.blocked_count,
            "drift_metrics": self.drift_metrics.to_dict(),
            "rankings": {
                qid: [item.to_dict() for item in items]
                for qid, items in self.rankings.items()
            },
        }
