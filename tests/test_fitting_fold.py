"""Unit tests for fitting_fold deterministic multi-section exact reduction."""

from __future__ import annotations

import unittest
from dataclasses import replace

from catenary_arm_select.fitting_fold import FittingFoldService, GradientFoldState
from catenary_arm_select.load_scale import LoadScaleService
from catenary_arm_select.span_intake import SpanIntakeService, VALID_BATCH_MODES


class TestFittingFold(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SpanIntakeService()
        self.scaler = LoadScaleService()
        self.fold = FittingFoldService()
        self.dataset = self.intake.build_corridor_dataset(
            num_queries=6, skus_per_query=4, placeholder_every=5, seed=31
        )
        self.cal = self.scaler.fit_shift_invariant_stats(self.dataset)
        self.weights = (0.12, -0.08, -0.22, -0.15, -0.05, 0.18)
        self.bias = 0.5

    def test_five_mode_reduction_bit_parity(self) -> None:
        results = {}
        for mode in VALID_BATCH_MODES:
            slices, _ = self.intake.ingest(self.dataset, mode=mode, batch_size=3, seed=99)
            partials = []
            for slc in slices:
                scaled, _ = self.scaler.transform_batch(slc.candidates, self.cal)
                partials.append(self.fold.fold_gradient_slice(scaled, self.weights, self.bias))
            merged = self.fold.merge_gradient_states(partials)
            results[mode] = self.fold.finalize_gradient_state(merged, self.weights, regularization_l2=0.01)

        base = results["full_section"]
        for mode in VALID_BATCH_MODES:
            cur = results[mode]
            self.assertEqual(base.grad_weights, cur.grad_weights)
            self.assertEqual(base.grad_bias, cur.grad_bias)
            self.assertEqual(base.mean_loss, cur.mean_loss)
            self.assertEqual(base.valid_count, cur.valid_count)

    def test_feature_moment_merge_order_independence(self) -> None:
        slices, _ = self.intake.ingest(self.dataset, mode="sharded", batch_size=4)
        states = []
        for slc in slices:
            scaled, _ = self.scaler.transform_batch(slc.candidates, self.cal)
            states.append(self.fold.fold_feature_slice(scaled))
        forward = self.fold.finalize_feature_state(self.fold.merge_feature_states(states))
        backward = self.fold.finalize_feature_state(self.fold.merge_feature_states(reversed(states)))
        self.assertEqual(forward.weighted_means, backward.weighted_means)
        self.assertEqual(forward.weighted_variances, backward.weighted_variances)

    def test_placeholders_contribute_zero_to_gradient_and_moments(self) -> None:
        clean = [c for c in self.dataset if not c.is_placeholder_sku]
        s_clean, _ = self.scaler.transform_batch(clean, self.cal)
        s_padded, _ = self.scaler.transform_batch(self.dataset, self.cal)

        g_clean = self.fold.finalize_gradient_state(
            self.fold.fold_gradient_slice(s_clean, self.weights, self.bias), self.weights, 0.01
        )
        g_padded = self.fold.finalize_gradient_state(
            self.fold.fold_gradient_slice(s_padded, self.weights, self.bias), self.weights, 0.01
        )
        self.assertEqual(g_clean.grad_weights, g_padded.grad_weights)
        self.assertEqual(g_clean.grad_bias, g_padded.grad_bias)
        self.assertGreater(g_padded.placeholder_skipped, 0)

    def test_quarantined_items_skipped_via_guard_factors(self) -> None:
        clean = [c for c in self.dataset if not c.is_placeholder_sku]
        scaled, _ = self.scaler.transform_batch(clean, self.cal)
        target_key = scaled[0].canonical_key()
        factors = {target_key: 0.0}
        state = self.fold.fold_gradient_slice(scaled, self.weights, self.bias, guard_factors=factors)
        self.assertEqual(state.quarantined_skipped, 1)
        self.assertEqual(state.valid_count, len(clean) - 1)

    def test_empty_and_all_placeholder_fold_returns_zero_gradient(self) -> None:
        only_pads = [replace(c, is_placeholder_sku=True, section_weight=0.0) for c in self.dataset[:3]]
        scaled, _ = self.scaler.transform_batch(only_pads, self.cal)
        state = self.fold.fold_gradient_slice(scaled, self.weights, self.bias)
        reduced = self.fold.finalize_gradient_state(state, self.weights, regularization_l2=0.01)
        self.assertEqual(reduced.valid_count, 0)
        self.assertEqual(reduced.grad_weights, (0.0,) * 6)
        self.assertEqual(reduced.grad_bias, 0.0)

    def test_gradient_state_serialization_roundtrip_structure(self) -> None:
        scaled, _ = self.scaler.transform_batch(self.dataset[:4], self.cal)
        state = self.fold.fold_gradient_slice(scaled, self.weights, self.bias)
        payload = state.to_serializable()
        self.assertEqual(payload["dim_count"], 6)
        self.assertEqual(len(payload["grad_w_num"]), 6)
        merged_empty = self.fold.merge_gradient_states((GradientFoldState.empty(), state))
        self.assertEqual(merged_empty.grad_w_num, state.grad_w_num)


if __name__ == "__main__":
    unittest.main()
