"""Unit tests for span_intake micro-batch slicing, masking, and survey-window filtering."""

from __future__ import annotations

import unittest
from dataclasses import replace

from catenary_arm_select.span_intake import (
    ArmCandidate,
    IntakeValidationError,
    SpanIntakeService,
    SpanWindowPolicy,
)


class TestSpanIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SpanIntakeService()
        self.base_data = self.svc.build_corridor_dataset(num_queries=4, skus_per_query=3, seed=11)

    def test_five_slicing_modes_cover_all_candidates(self) -> None:
        for mode in ("single", "micro_batch", "full_section", "shuffled", "sharded"):
            slices, summary = self.svc.ingest(self.base_data, mode=mode, batch_size=5, seed=7)
            flat = [c for slc in slices for c in slc.candidates]
            self.assertEqual(len(flat), len(self.base_data))
            self.assertEqual(summary.accepted_count, len(self.base_data))
            self.assertEqual(summary.slice_count, len(slices))

    def test_placeholder_sku_mask_tagging_zeros_weight(self) -> None:
        pad_by_prefix = replace(self.base_data[0], fitting_sku="PAD-EXTRA-01", section_weight=2.5)
        pad_by_zero = replace(self.base_data[1], fitting_sku="ARM-350-AL70-A1", section_weight=0.0)
        slices, summary = self.svc.ingest([self.base_data[2], pad_by_prefix, pad_by_zero])
        flat = [c for slc in slices for c in slc.candidates]
        self.assertEqual(summary.placeholder_count, 2)
        self.assertEqual(summary.accepted_count, 1)
        for item in flat:
            if item.is_placeholder_sku:
                self.assertEqual(item.section_weight, 0.0)
                self.assertEqual(item.suitability_score, 0.0)

    def test_survey_window_cutoff_and_section_filter(self) -> None:
        base_ts = self.base_data[0].survey_ts
        old_item = replace(self.base_data[0], survey_ts=base_ts - 90000)
        future_item = replace(self.base_data[1], survey_ts=base_ts + 50000)
        policy = SpanWindowPolicy(
            cutoff_ts=base_ts + 1000,
            max_late_sec=3600,
            allowed_sections=("SEC-01", "SEC-02"),
        )
        _, summary = self.svc.ingest([old_item, future_item, *self.base_data], policy=policy)
        self.assertGreaterEqual(summary.expired_count, 2)
        self.assertGreaterEqual(summary.section_filtered_count, 1)

    def test_batch_digest_invariant_to_order_and_placeholders(self) -> None:
        digest_orig = self.svc.compute_batch_digest(self.base_data)
        reversed_with_pad = list(reversed(self.base_data)) + [
            replace(self.base_data[0], fitting_sku="PLACEHOLDER-9", is_placeholder_sku=True, section_weight=0.0)
        ]
        digest_reordered = self.svc.compute_batch_digest(reversed_with_pad)
        self.assertEqual(digest_orig, digest_reordered)

    def test_invalid_inputs_raise_validation_error(self) -> None:
        bad_weight = replace(self.base_data[0], section_weight=-1.0)
        with self.assertRaises(IntakeValidationError):
            self.svc.ingest([bad_weight])
        with self.assertRaises(IntakeValidationError):
            self.svc.slice_candidates(self.base_data, mode="unsupported_mode")
        with self.assertRaises(IntakeValidationError):
            ArmCandidate.from_dict({"span_query_id": "Q1"})

    def test_sharded_slices_group_by_section_id(self) -> None:
        slices = self.svc.slice_candidates(self.base_data, mode="sharded", batch_size=10)
        self.assertGreaterEqual(len(slices), 2)
        for slc in slices:
            sections = {c.section_id for c in slc.candidates}
            self.assertEqual(sections, {slc.shard_key})


if __name__ == "__main__":
    unittest.main()
