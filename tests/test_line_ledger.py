"""Unit tests for line_ledger SQLite WAL persistence, locking, idempotency, retraction, rollback."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest

from catenary_arm_select.line_ledger import (
    BlockedFittingRecord,
    IdempotencyConflict,
    LineLedgerService,
    OptimisticLockConflict,
)


class TestLineLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = LineLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_bootstrap_initializes_active_rule_and_checkpoint(self) -> None:
        rule = self.ledger.get_active_rule()
        ckpt = self.ledger.get_active_checkpoint(rule.rule_version)
        self.assertEqual(rule.rule_version, "rule-v1")
        self.assertEqual(rule.lock_revision, 1)
        self.assertEqual(ckpt.commit_seq, 0)
        self.assertTrue(ckpt.is_active)

    def test_idempotent_commit_and_digest_conflict(self) -> None:
        rule = self.ledger.get_active_rule()
        w1 = (0.14, -0.07, -0.20, -0.14, -0.04, 0.19)
        dw1 = (0.02, 0.01, 0.02, 0.01, 0.01, 0.01)
        rec1, ckpt1, replay1 = self.ledger.commit_section_update(
            commit_key="sec01-batch-01",
            section_id="SEC-01",
            rule_version=rule.rule_version,
            expected_lock_revision=rule.lock_revision,
            batch_digest="digest-aaa",
            candidate_count=12,
            valid_count=10,
            new_weights=w1,
            new_bias=0.52,
            delta_weights=dw1,
            delta_bias=0.02,
            grad_norm=0.45,
            effective_count=10,
            weight_sum=10.0,
        )
        self.assertFalse(replay1)
        self.assertEqual(ckpt1.commit_seq, 1)

        rec2, ckpt2, replay2 = self.ledger.commit_section_update(
            commit_key="sec01-batch-01",
            section_id="SEC-01",
            rule_version=rule.rule_version,
            expected_lock_revision=rule.lock_revision,
            batch_digest="digest-aaa",
            candidate_count=12,
            valid_count=10,
            new_weights=w1,
            new_bias=0.52,
            delta_weights=dw1,
            delta_bias=0.02,
            grad_norm=0.45,
            effective_count=10,
            weight_sum=10.0,
        )
        self.assertTrue(replay2)
        self.assertEqual(rec1.commit_key, rec2.commit_key)
        self.assertEqual(ckpt1.checkpoint_id, ckpt2.checkpoint_id)

        with self.assertRaises(IdempotencyConflict):
            self.ledger.commit_section_update(
                commit_key="sec01-batch-01",
                section_id="SEC-01",
                rule_version=rule.rule_version,
                expected_lock_revision=rule.lock_revision + 1,
                batch_digest="digest-DIFFERENT",
                candidate_count=12,
                valid_count=10,
                new_weights=w1,
                new_bias=0.52,
                delta_weights=dw1,
                delta_bias=0.02,
                grad_norm=0.45,
                effective_count=10,
                weight_sum=10.0,
            )

    def test_optimistic_lock_conflict_and_rollback_isolation(self) -> None:
        r1 = self.ledger.get_active_rule()
        self.ledger.commit_section_update(
            commit_key="k-v1-1",
            section_id="SEC-01",
            rule_version="rule-v1",
            expected_lock_revision=r1.lock_revision,
            batch_digest="d-v1-1",
            candidate_count=8,
            valid_count=8,
            new_weights=(0.15, -0.06, -0.21, -0.14, -0.05, 0.19),
            new_bias=0.51,
            delta_weights=(0.03, 0.02, 0.01, 0.01, 0.0, 0.01),
            delta_bias=0.01,
            grad_norm=0.2,
            effective_count=8,
            weight_sum=8.0,
        )
        with self.assertRaises(OptimisticLockConflict):
            self.ledger.commit_section_update(
                commit_key="k-v1-stale",
                section_id="SEC-01",
                rule_version="rule-v1",
                expected_lock_revision=r1.lock_revision,
                batch_digest="d-stale",
                candidate_count=4,
                valid_count=4,
                new_weights=(0.16, -0.06, -0.21, -0.14, -0.05, 0.19),
                new_bias=0.52,
                delta_weights=(0.01, 0.0, 0.0, 0.0, 0.0, 0.0),
                delta_bias=0.01,
                grad_norm=0.1,
                effective_count=4,
                weight_sum=4.0,
            )

        self.ledger.register_rule_version(
            rule_version="rule-v2",
            initial_weights=(0.9, -0.9, -0.9, -0.9, -0.9, 0.9),
            initial_bias=0.1,
        )
        r2 = self.ledger.get_active_rule()
        self.ledger.commit_section_update(
            commit_key="k-v2-1",
            section_id="SEC-02",
            rule_version="rule-v2",
            expected_lock_revision=r2.lock_revision,
            batch_digest="d-v2-1",
            candidate_count=6,
            valid_count=6,
            new_weights=(0.88, -0.88, -0.88, -0.88, -0.88, 0.88),
            new_bias=0.12,
            delta_weights=(-0.02, 0.02, 0.02, 0.02, 0.02, -0.02),
            delta_bias=0.02,
            grad_norm=0.3,
            effective_count=6,
            weight_sum=6.0,
        )

        rb = self.ledger.rollback_to_rule("rule-v1", reason="bad v2")
        self.assertEqual(rb.restored_rule.rule_version, "rule-v1")
        self.assertEqual(rb.rolled_back_versions, ("rule-v2",))
        self.assertEqual(rb.rolled_back_commits, 1)
        self.assertEqual(rb.restored_checkpoint.weights, (0.15, -0.06, -0.21, -0.14, -0.05, 0.19))
        self.assertAlmostEqual(rb.restored_checkpoint.bias, 0.51)

    def test_retract_section_rebuilds_clean_checkpoint(self) -> None:
        base_ckpt = self.ledger.get_active_checkpoint("rule-v1")
        r1 = self.ledger.get_active_rule()
        d1 = (0.02, -0.01, 0.01, 0.0, 0.01, -0.01)
        w1 = tuple(a + b for a, b in zip(base_ckpt.weights, d1))
        self.ledger.commit_section_update(
            commit_key="sec-a",
            section_id="SEC-01",
            rule_version="rule-v1",
            expected_lock_revision=r1.lock_revision,
            batch_digest="da",
            candidate_count=4,
            valid_count=4,
            new_weights=w1,
            new_bias=base_ckpt.bias + 0.03,
            delta_weights=d1,
            delta_bias=0.03,
            grad_norm=0.1,
            effective_count=4,
            weight_sum=4.0,
        )
        r1_b = self.ledger.get_active_rule()
        d2 = (0.05, 0.05, 0.05, 0.05, 0.05, 0.05)
        w2 = tuple(a + b for a, b in zip(w1, d2))
        self.ledger.commit_section_update(
            commit_key="sec-b",
            section_id="SEC-02",
            rule_version="rule-v1",
            expected_lock_revision=r1_b.lock_revision,
            batch_digest="db",
            candidate_count=4,
            valid_count=4,
            new_weights=w2,
            new_bias=base_ckpt.bias + 0.08,
            delta_weights=d2,
            delta_bias=0.05,
            grad_norm=0.2,
            effective_count=4,
            weight_sum=4.0,
        )

        rebuilt = self.ledger.retract_section("sec-b")
        for got, exp in zip(rebuilt.weights, w1):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertAlmostEqual(rebuilt.bias, base_ckpt.bias + 0.03, places=12)

    def test_blocked_fittings_are_persisted_and_queryable(self) -> None:
        r1 = self.ledger.get_active_rule()
        ev = BlockedFittingRecord(
            block_id="blk-001",
            span_query_id="SPAN-01",
            fitting_sku="SKU-BAD",
            section_id="SEC-09",
            rule_version="rule-v1",
            violation_kind="WIND_LOAD_OVERLOAD",
            action="QUARANTINE",
            penalty_factor=0.0,
            metric_value=8.9,
            threshold_value=6.5,
            recorded_ts=1735689600,
        )
        self.ledger.commit_section_update(
            commit_key="k-blk",
            section_id="SEC-09",
            rule_version="rule-v1",
            expected_lock_revision=r1.lock_revision,
            batch_digest="dblk",
            candidate_count=5,
            valid_count=4,
            new_weights=self.ledger.get_active_checkpoint().weights,
            new_bias=0.5,
            delta_weights=(0.0,) * 6,
            delta_bias=0.0,
            grad_norm=0.0,
            effective_count=4,
            weight_sum=4.0,
            blocked_events=(ev,),
        )
        rows = self.ledger.list_blocked_fittings(section_id="SEC-09")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].fitting_sku, "SKU-BAD")

    def test_disk_database_enables_sqlite_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "catenary_wal.db")
            disk_ledger = LineLedgerService(db_file)
            try:
                conn = sqlite3.connect(db_file)
                try:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(mode.lower(), "wal")
            finally:
                disk_ledger.close()


if __name__ == "__main__":
    unittest.main()
