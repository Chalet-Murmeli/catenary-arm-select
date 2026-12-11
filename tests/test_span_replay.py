"""Unit tests for span_replay 5-mode parity, rollback fault replay, and memory benchmark."""

from __future__ import annotations

import unittest

from catenary_arm_select.span_intake import SpanIntakeService
from catenary_arm_select.span_replay import SpanReplayService


class TestSpanReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.replay = SpanReplayService()
        self.intake = SpanIntakeService()

    def test_five_mode_end_to_end_parity(self) -> None:
        report = self.replay.verify_five_mode_parity(batch_size=3, top_k=3, seed=71)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_score_diff, 0.0)
        self.assertTrue(report.rankings_identical)

    def test_placeholder_and_shift_invariance_replay(self) -> None:
        report = self.replay.verify_placeholder_and_shift_invariance(seed=72)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.placeholder_weight_diff, 0.0)
        self.assertEqual(report.placeholder_bias_diff, 0.0)
        self.assertLessEqual(report.shift_max_feature_diff, 1e-6)
        self.assertTrue(report.zero_variance_finite)
        self.assertEqual(report.sentinel_isolated_count, 1)

    def test_concurrent_rollback_dirty_state_replay(self) -> None:
        report = self.replay.verify_concurrent_rollback_isolation()
        self.assertTrue(report.all_passed)
        self.assertTrue(report.stale_lock_rejected)
        self.assertTrue(report.restored_weights_exact)
        self.assertTrue(report.retraction_restored_clean)
        self.assertTrue(report.post_rollback_isolated)
        self.assertIn("rule-v2", report.rolled_back_versions)

    def test_streaming_bounded_memory_benchmark(self) -> None:
        small = self.replay.run_streaming_memory_benchmark(total_items=120, num_batches=6, seed=73)
        larger = self.replay.run_streaming_memory_benchmark(total_items=360, num_batches=18, seed=73)
        self.assertTrue(small.memory_bounded)
        self.assertTrue(larger.memory_bounded)
        self.assertEqual(larger.valid_items, 360)
        self.assertLess(larger.peak_memory_kb, 4096.0)

    def test_full_fault_replay_bundle_passes(self) -> None:
        bundle = self.replay.run_full_fault_replay()
        self.assertTrue(bundle["all_passed"])
        self.assertTrue(bundle["five_mode_parity"]["all_passed"])
        self.assertTrue(bundle["invariance"]["all_passed"])
        self.assertTrue(bundle["rollback_isolation"]["all_passed"])

    def test_custom_dataset_parity_across_all_modes(self) -> None:
        custom = self.intake.build_corridor_dataset(
            num_queries=5, skus_per_query=5, sections=("SEC-A", "SEC-B"), placeholder_every=4, seed=79
        )
        report = self.replay.verify_five_mode_parity(candidates=custom, batch_size=5, top_k=4, seed=79)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.modes_checked), 5)


if __name__ == "__main__":
    unittest.main()
