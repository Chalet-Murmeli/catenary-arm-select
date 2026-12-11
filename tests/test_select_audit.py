"""Unit tests for select_audit reconciliation, anomalous section hold, and retraction."""

from __future__ import annotations

import unittest
from dataclasses import replace

from catenary_arm_select.line_ledger import LineLedgerService, OptimisticLockConflict
from catenary_arm_select.select_audit import AuditThresholds, SelectAuditService
from catenary_arm_select.span_intake import SpanIntakeService


class TestSelectAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SpanIntakeService()
        self.ledger = LineLedgerService(":memory:")
        self.audit = SelectAuditService(ledger=self.ledger)
        self.dataset = self.intake.build_corridor_dataset(
            num_queries=4, skus_per_query=4, sections=("SEC-01", "SEC-02"), seed=61
        )

    def tearDown(self) -> None:
        self.ledger.close()

    def test_execute_selection_commits_and_reports_drift_telemetry(self) -> None:
        out = self.audit.execute_selection(
            commit_key="audit-001",
            section_id="SEC-01",
            candidates=self.dataset,
            mode="micro_batch",
            batch_size=4,
            top_k=3,
        )
        self.assertEqual(out.audit_status, "COMMITTED")
        self.assertEqual(out.checkpoint_seq, 1)
        self.assertGreater(out.drift_metrics.l2_weight_delta, 0.0)
        self.assertEqual(out.drift_metrics.compared_queries, 4)
        self.assertEqual(len(out.rankings), 4)

    def test_anomalous_section_hold_blocks_checkpoint(self) -> None:
        # Poison more than 50% of candidates with severe wind/clearance overloads
        poisoned = [
            replace(c, wind_load_kn=9.5, stagger_mm=520.0) if idx < 10 else c
            for idx, c in enumerate(self.dataset)
        ]
        ckpt_before = self.ledger.get_active_checkpoint()
        out = self.audit.execute_selection(
            commit_key="audit-poison",
            section_id="SEC-BAD",
            candidates=poisoned,
        )
        ckpt_after = self.ledger.get_active_checkpoint()
        self.assertEqual(out.audit_status, "HELD")
        self.assertIn("quarantine_ratio", out.hold_reason)
        self.assertEqual(ckpt_before.checkpoint_id, ckpt_after.checkpoint_id)
        self.assertEqual(ckpt_before.weights, ckpt_after.weights)

    def test_late_section_retraction_restores_clean_weights(self) -> None:
        sec1 = self.intake.build_corridor_dataset(num_queries=3, sections=("SEC-01",), seed=62)
        sec2 = self.intake.build_corridor_dataset(num_queries=3, sections=("SEC-02",), seed=63)
        out1 = self.audit.execute_selection("commit-s1", "SEC-01", sec1)
        self.audit.execute_selection("commit-s2", "SEC-02", sec2)
        rebuilt = self.audit.retract_section("commit-s2")
        for got, exp in zip(rebuilt.weights, out1.weights):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertAlmostEqual(rebuilt.bias, out1.bias, places=12)

    def test_idempotent_replay_returns_existing_commit_without_double_apply(self) -> None:
        first = self.audit.execute_selection("idem-01", "SEC-01", self.dataset)
        second = self.audit.execute_selection("idem-01", "SEC-01", list(reversed(self.dataset)))
        self.assertEqual(first.audit_status, "COMMITTED")
        self.assertEqual(second.audit_status, "IDEMPOTENT_REPLAY")
        self.assertEqual(first.weights, second.weights)
        self.assertEqual(first.checkpoint_seq, second.checkpoint_seq)

    def test_excessive_score_drift_threshold_triggers_hold(self) -> None:
        strict_audit = SelectAuditService(
            ledger=self.ledger,
            thresholds=AuditThresholds(max_quarantine_ratio=0.4, max_score_drift=1e-7),
        )
        out = strict_audit.execute_selection("drift-hold", "SEC-01", self.dataset)
        self.assertEqual(out.audit_status, "HELD")
        self.assertIn("max_abs_score_drift", out.hold_reason)

    def test_stale_lock_revision_raises_and_audit_snapshot_reflects_commits(self) -> None:
        first = self.audit.execute_selection("snap-01", "SEC-01", self.dataset)
        with self.assertRaises(OptimisticLockConflict):
            self.audit.execute_selection(
                "snap-stale",
                "SEC-01",
                self.dataset,
                expected_lock_revision=first.lock_revision - 1,
            )
        snap = self.audit.get_audit_snapshot(section_id="SEC-01")
        self.assertEqual(snap["summary"]["committed_active"], 1)
        self.assertEqual(snap["active_checkpoint"]["commit_seq"], 1)


if __name__ == "__main__":
    unittest.main()
