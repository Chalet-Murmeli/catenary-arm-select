"""Transactional selection orchestration, pre/post drift reconciliation, and hold gates."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Iterable, Sequence

from catenary_arm_select.arm_scorer.contracts import RankedFitting, ScorerConfig, ScorerState
from catenary_arm_select.arm_scorer.service import ArmScorerService
from catenary_arm_select.cantilever_guard.service import CantileverGuardService
from catenary_arm_select.line_ledger.contracts import (
    BlockedFittingRecord,
    RollbackResult,
    ScorerCheckpoint,
)
from catenary_arm_select.line_ledger.service import LineLedgerService
from catenary_arm_select.load_scale.contracts import ScaledArmFeature
from catenary_arm_select.load_scale.service import LoadScaleService
from catenary_arm_select.span_intake.contracts import ArmCandidate, SpanWindowPolicy
from catenary_arm_select.span_intake.service import SpanIntakeService

from .contracts import AuditThresholds, DriftMetrics, SelectionAuditOutcome


class SelectAuditService:
    """Coordinates intake, scaling, safety gating, ranking, reconciliation, and commit."""

    def __init__(
        self,
        ledger: LineLedgerService,
        thresholds: AuditThresholds | None = None,
        intake_service: SpanIntakeService | None = None,
        scale_service: LoadScaleService | None = None,
        guard_service: CantileverGuardService | None = None,
        scorer_service: ArmScorerService | None = None,
    ) -> None:
        self._ledger = ledger
        self._thresholds = thresholds or AuditThresholds()
        self._intake = intake_service or SpanIntakeService()
        self._scaler = scale_service or LoadScaleService()
        self._guard = guard_service or CantileverGuardService()
        self._scorer = scorer_service or ArmScorerService()

    @property
    def ledger(self) -> LineLedgerService:
        return self._ledger

    @staticmethod
    def compute_drift_metrics(
        pre_rankings: dict[str, list[RankedFitting]],
        post_rankings: dict[str, list[RankedFitting]],
        delta_weights: Sequence[float],
        delta_bias: float,
    ) -> DriftMetrics:
        l2_delta = math.sqrt(math.fsum(d * d for d in list(delta_weights) + [delta_bias]))
        all_queries = sorted(set(pre_rankings) | set(post_rankings))
        if not all_queries:
            return DriftMetrics(0.0, 0.0, l2_delta, 1.0, 0)

        drifts: list[float] = []
        overlaps: list[float] = []
        for qid in all_queries:
            pre_map = {r.fitting_sku: r.predicted_score for r in pre_rankings.get(qid, [])}
            post_map = {r.fitting_sku: r.predicted_score for r in post_rankings.get(qid, [])}
            common, union = set(pre_map) & set(post_map), set(pre_map) | set(post_map)
            if union:
                overlaps.append(len(common) / float(len(union)))
            for sku in sorted(common):
                drifts.append(abs(post_map[sku] - pre_map[sku]))

        max_drift = max(drifts) if drifts else 0.0
        mean_drift = (math.fsum(drifts) / len(drifts)) if drifts else 0.0
        overlap_ratio = (math.fsum(overlaps) / len(overlaps)) if overlaps else 1.0
        return DriftMetrics(max_drift, mean_drift, l2_delta, overlap_ratio, len(all_queries))

    def execute_selection(
        self,
        commit_key: str,
        section_id: str,
        candidates: Iterable[ArmCandidate],
        mode: str = "micro_batch",
        batch_size: int = 4,
        top_k: int = 3,
        expected_lock_revision: int | None = None,
        expected_rule_version: str | None = None,
        policy: SpanWindowPolicy | None = None,
        seed: int = 42,
    ) -> SelectionAuditOutcome:
        """Run full reconciled cantilever hardware ranking and transactional checkpoint update."""
        active_rule = self._ledger.get_active_rule()
        active_ckpt = self._ledger.get_active_checkpoint(active_rule.rule_version)
        pinned_rule_ver = expected_rule_version or active_rule.rule_version
        pinned_lock_rev = active_rule.lock_revision if expected_lock_revision is None else int(expected_lock_revision)

        slices, intake_summary = self._intake.ingest(candidates, mode=mode, batch_size=batch_size, policy=policy, seed=seed)
        calibration = self._scaler.calibration_from_rule(active_rule)
        scaled_slices: list[list[ScaledArmFeature]] = []
        flat_scaled: list[ScaledArmFeature] = []
        for slc in slices:
            scaled_rows, _ = self._scaler.transform_batch(slc.candidates, calibration)
            scaled_slices.append(scaled_rows)
            flat_scaled.extend(scaled_rows)

        guard_report = self._guard.evaluate_batch(flat_scaled, enable_mad_filter=True)
        current_state = ScorerState(active_ckpt.weights, active_ckpt.bias, active_ckpt.commit_seq)
        scorer_cfg = ScorerConfig(
            active_rule.regularization_l2, active_rule.clip_norm, active_rule.step_rate, active_rule.decay_factor
        )
        pre_rankings = self._scorer.score_candidates(flat_scaled, current_state, guard_report, top_k=top_k, config=scorer_cfg)
        step_result = self._scorer.run_step(scaled_slices, current_state, guard_report, config=scorer_cfg)
        post_rankings = self._scorer.score_candidates(flat_scaled, step_result.updated_state, guard_report, top_k=top_k, config=scorer_cfg)
        drift = self.compute_drift_metrics(pre_rankings, post_rankings, step_result.delta_weights, step_result.delta_bias)

        hold_reason = ""
        if guard_report.quarantine_ratio > self._thresholds.max_quarantine_ratio:
            hold_reason = f"quarantine_ratio={guard_report.quarantine_ratio:.3f} exceeds limit={self._thresholds.max_quarantine_ratio:.3f}"
        elif drift.max_abs_score_drift > self._thresholds.max_score_drift:
            hold_reason = f"max_abs_score_drift={drift.max_abs_score_drift:.4f} exceeds limit={self._thresholds.max_score_drift:.4f}"
        elif step_result.reduced_gradient.valid_count < self._thresholds.min_valid_candidates:
            hold_reason = "no eligible valid candidates remained after safety gating"

        blocked_count = guard_report.quarantined_count + guard_report.downweighted_count
        if hold_reason:
            return SelectionAuditOutcome(
                "HELD", hold_reason, commit_key, section_id, active_rule.rule_version, active_rule.lock_revision,
                active_ckpt.commit_seq, intake_summary.batch_digest, active_ckpt.weights, active_ckpt.bias,
                step_result.raw_grad_norm, step_result.reduced_gradient.mean_loss, intake_summary,
                guard_report.quarantine_ratio, blocked_count, drift, pre_rankings,
            )

        now_ts = int(time.time())
        blocked_records = [
            BlockedFittingRecord(
                hashlib.sha256(f"{commit_key}|{d.span_query_id}|{d.fitting_sku}|{d.violation_kind}".encode("utf-8")).hexdigest()[:20],
                d.span_query_id, d.fitting_sku, d.section_id, active_rule.rule_version,
                d.violation_kind, d.action, d.weight_factor, d.metric_value, d.threshold_value, now_ts,
            )
            for d in guard_report.decisions if d.action in ("QUARANTINE", "DOWNWEIGHT")
        ]

        _, committed_ckpt, is_replay = self._ledger.commit_section_update(
            commit_key, section_id, pinned_rule_ver, pinned_lock_rev, intake_summary.batch_digest,
            intake_summary.total_received, step_result.reduced_gradient.valid_count,
            step_result.updated_state.weights, step_result.updated_state.bias,
            step_result.delta_weights, step_result.delta_bias, step_result.effective_grad_norm,
            step_result.reduced_gradient.valid_count, step_result.reduced_gradient.total_weight, blocked_records,
        )
        refreshed_rule = self._ledger.get_active_rule()
        return SelectionAuditOutcome(
            "IDEMPOTENT_REPLAY" if is_replay else "COMMITTED", "", commit_key, section_id,
            committed_ckpt.rule_version, refreshed_rule.lock_revision, committed_ckpt.commit_seq,
            intake_summary.batch_digest, committed_ckpt.weights, committed_ckpt.bias,
            step_result.effective_grad_norm, step_result.reduced_gradient.mean_loss,
            intake_summary, guard_report.quarantine_ratio, blocked_count, drift, post_rankings,
        )

    def retract_section(self, commit_key: str) -> ScorerCheckpoint:
        return self._ledger.retract_section(commit_key)

    def rollback_rule(self, target_rule_version: str, reason: str = "operator rollback") -> RollbackResult:
        return self._ledger.rollback_to_rule(target_rule_version, reason=reason)

    def get_audit_snapshot(self, section_id: str | None = None, limit: int = 50) -> dict[str, Any]:
        active_rule = self._ledger.get_active_rule()
        active_ckpt = self._ledger.get_active_checkpoint(active_rule.rule_version)
        commits = self._ledger.list_commits(section_id=section_id, limit=limit)
        blocked = self._ledger.list_blocked_fittings(section_id=section_id, limit=limit)
        return {
            "active_rule": active_rule.to_dict(),
            "active_checkpoint": active_ckpt.to_dict(),
            "commits": [c.to_dict() for c in commits],
            "blocked_fittings": [b.to_dict() for b in blocked],
            "summary": {
                "commit_count": len(commits),
                "committed_active": sum(1 for c in commits if c.status == "COMMITTED"),
                "retracted_count": sum(1 for c in commits if c.status == "RETRACTED"),
                "rolled_back_count": sum(1 for c in commits if c.status == "ROLLED_BACK"),
                "blocked_count": len(blocked),
            },
        }
