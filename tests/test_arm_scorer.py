"""Unit tests for arm_scorer post-reduction clipping, step decay, and deterministic Top-K."""

from __future__ import annotations

import unittest
from dataclasses import replace

from catenary_arm_select.arm_scorer import ArmScorerService, ScorerConfig, ScorerState
from catenary_arm_select.cantilever_guard import CantileverGuardService
from catenary_arm_select.load_scale import LoadScaleService
from catenary_arm_select.span_intake import SpanIntakeService


class TestArmScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SpanIntakeService()
        self.scaler = LoadScaleService()
        self.guard = CantileverGuardService()
        self.scorer = ArmScorerService()
        self.dataset = self.intake.build_corridor_dataset(num_queries=5, skus_per_query=4, seed=41)
        self.cal = self.scaler.fit_shift_invariant_stats(self.dataset)
        self.state = ScorerState(weights=(0.12, -0.08, -0.22, -0.15, -0.05, 0.18), bias=0.5, step_index=0)

    def test_post_accumulation_clipping_preserves_batch_parity(self) -> None:
        # Tight clip_norm triggers clipping; post-accumulation clipping keeps single/micro/full identical
        tight_cfg = ScorerConfig(regularization_l2=0.01, clip_norm=0.05, step_rate=0.1, decay_factor=0.1)
        full_slices, _ = self.intake.ingest(self.dataset, mode="full_section")
        micro_slices, _ = self.intake.ingest(self.dataset, mode="micro_batch", batch_size=2)
        single_slices, _ = self.intake.ingest(self.dataset, mode="single")

        def run(slices):
            scaled_slices = [self.scaler.transform_batch(s.candidates, self.cal)[0] for s in slices]
            return self.scorer.run_step(scaled_slices, self.state, config=tight_cfg)

        res_full = run(full_slices)
        res_micro = run(micro_slices)
        res_single = run(single_slices)

        self.assertTrue(res_full.was_clipped)
        self.assertAlmostEqual(res_full.effective_grad_norm, 0.05, places=10)
        self.assertEqual(res_full.updated_state.weights, res_micro.updated_state.weights)
        self.assertEqual(res_full.updated_state.weights, res_single.updated_state.weights)
        self.assertEqual(res_full.updated_state.bias, res_micro.updated_state.bias)

    def test_deterministic_tie_breaking_ranking(self) -> None:
        base_item = self.dataset[0]
        tied = [
            replace(base_item, fitting_sku="ARM-350-Z9"),
            replace(base_item, fitting_sku="ARM-350-A1"),
            replace(base_item, fitting_sku="ARM-350-K5"),
        ]
        scaled_fwd, _ = self.scaler.transform_batch(tied, self.cal)
        scaled_rev, _ = self.scaler.transform_batch(list(reversed(tied)), self.cal)
        rank_fwd = self.scorer.score_candidates(scaled_fwd, self.state, top_k=3)[base_item.span_query_id]
        rank_rev = self.scorer.score_candidates(scaled_rev, self.state, top_k=3)[base_item.span_query_id]

        expected_order = ["ARM-350-A1", "ARM-350-K5", "ARM-350-Z9"]
        self.assertEqual([r.fitting_sku for r in rank_fwd], expected_order)
        self.assertEqual([r.fitting_sku for r in rank_rev], expected_order)

    def test_placeholder_excluded_from_gradient_and_topk(self) -> None:
        pad = replace(
            self.dataset[0],
            fitting_sku="PAD-HIGH-SCORE",
            suitability_score=1.0,
            section_weight=0.0,
            is_placeholder_sku=True,
        )
        scaled_clean, _ = self.scaler.transform_batch(self.dataset, self.cal)
        scaled_with_pad, _ = self.scaler.transform_batch([*self.dataset, pad], self.cal)

        step_clean = self.scorer.run_step([scaled_clean], self.state)
        step_pad = self.scorer.run_step([scaled_with_pad], self.state)
        self.assertEqual(step_clean.updated_state.weights, step_pad.updated_state.weights)

        rankings = self.scorer.score_candidates(scaled_with_pad, step_pad.updated_state, top_k=10)
        all_ranked_skus = [r.fitting_sku for rows in rankings.values() for r in rows]
        self.assertNotIn("PAD-HIGH-SCORE", all_ranked_skus)

    def test_step_decay_schedule_reduces_learning_rate(self) -> None:
        scaled, _ = self.scaler.transform_batch(self.dataset, self.cal)
        cfg = ScorerConfig(step_rate=0.2, decay_factor=0.5, clip_norm=5.0)
        res0 = self.scorer.run_step([scaled], replace(self.state, step_index=0), config=cfg)
        res4 = self.scorer.run_step([scaled], replace(self.state, step_index=4), config=cfg)
        self.assertAlmostEqual(res0.effective_lr, 0.2, places=10)
        self.assertAlmostEqual(res4.effective_lr, 0.2 / 3.0, places=10)

    def test_quarantined_sku_omitted_from_topk_recommendations(self) -> None:
        overloaded = replace(self.dataset[0], fitting_sku="ARM-OVERLOAD-X1", wind_load_kn=9.8)
        batch = [overloaded, *self.dataset[1:4]]
        scaled, _ = self.scaler.transform_batch(batch, self.cal)
        guard_rep = self.guard.evaluate_batch(scaled)
        rankings = self.scorer.score_candidates(scaled, self.state, guard_report=guard_rep, top_k=5)
        skus = [r.fitting_sku for rows in rankings.values() for r in rows]
        self.assertNotIn("ARM-OVERLOAD-X1", skus)

    def test_empty_step_returns_unchanged_state(self) -> None:
        res = self.scorer.run_step([[]], self.state)
        self.assertEqual(res.updated_state, self.state)
        self.assertEqual(res.delta_bias, 0.0)
        self.assertEqual(res.raw_grad_norm, 0.0)


if __name__ == "__main__":
    unittest.main()
