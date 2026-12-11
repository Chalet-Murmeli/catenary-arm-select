"""Unit tests for load_scale shift-invariant scaling, sentinel isolation, and zero-variance guard."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

from catenary_arm_select.line_ledger import LineLedgerService
from catenary_arm_select.load_scale import LoadScaleService
from catenary_arm_select.span_intake import ArmCandidate, SpanIntakeService


class TestLoadScale(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SpanIntakeService()
        self.scaler = LoadScaleService()
        self.dataset = self.intake.build_corridor_dataset(num_queries=5, skus_per_query=3, seed=21)

    def test_large_offset_shift_invariant_scaling(self) -> None:
        shift = 1_000_000_000.0
        shifted = [
            replace(
                c,
                design_speed_kmh=c.design_speed_kmh + shift,
                stagger_mm=c.stagger_mm + shift,
            )
            for c in self.dataset
        ]
        cal_base = self.scaler.fit_shift_invariant_stats(self.dataset)
        cal_shift = self.scaler.fit_shift_invariant_stats(shifted)
        scaled_base, _ = self.scaler.transform_batch(self.dataset, cal_base)
        scaled_shift, _ = self.scaler.transform_batch(shifted, cal_shift)

        for rb, rs in zip(scaled_base, scaled_shift):
            for vb, vs in zip(rb.features, rs.features):
                self.assertLess(abs(vb - vs), 1e-6)

    def test_zero_variance_and_sentinel_isolation(self) -> None:
        altered = [
            replace(
                c,
                design_speed_kmh=350.0,
                ice_thickness_mm=0.0,
                wind_load_kn=-999.0 if idx == 0 else (float("nan") if idx == 1 else c.wind_load_kn),
            )
            for idx, c in enumerate(self.dataset)
        ]
        cal = self.scaler.fit_shift_invariant_stats(altered)
        self.assertTrue(cal.zero_variance_dims[0])
        self.assertTrue(cal.zero_variance_dims[3])
        self.assertEqual(cal.sentinel_counts[2], 2)

        scaled, summary = self.scaler.transform_batch(altered, cal)
        self.assertEqual(summary.sentinel_fields_isolated, 2)
        for row in scaled:
            self.assertEqual(row.features[0], 0.0)
            self.assertEqual(row.features[3], 0.0)
            for val in row.features:
                self.assertTrue(math.isfinite(val))
        self.assertEqual(scaled[0].features[2], 0.0)
        self.assertEqual(scaled[1].features[2], 0.0)

    def test_placeholder_slots_contribute_exact_zero(self) -> None:
        pad = ArmCandidate(
            span_query_id="SPAN-PAD",
            fitting_sku="PAD-SLOT-01",
            section_id="SEC-01",
            design_speed_kmh=99999.0,
            span_length_m=8888.0,
            wind_load_kn=777.0,
            ice_thickness_mm=666.0,
            stagger_mm=5555.0,
            tension_kn=444.0,
            suitability_score=1.0,
            section_weight=0.0,
            is_placeholder_sku=True,
            survey_ts=1735689600,
        )
        cal_clean = self.scaler.fit_shift_invariant_stats(self.dataset)
        cal_padded = self.scaler.fit_shift_invariant_stats([*self.dataset, pad])
        self.assertEqual(cal_clean.offsets, cal_padded.offsets)
        self.assertEqual(cal_clean.scales, cal_padded.scales)

        scaled_pad = self.scaler.scale_candidate(pad, cal_padded)
        self.assertFalse(scaled_pad.valid_mask)
        self.assertEqual(scaled_pad.effective_weight, 0.0)
        self.assertEqual(scaled_pad.features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_scale_with_active_rule_pins_ledger_version(self) -> None:
        ledger = LineLedgerService(":memory:")
        try:
            ledger.register_rule_version(
                rule_version="rule-v2-corridor",
                feature_offsets=(330.0, 50.0, 2.0, 4.0, 0.0, 28.0),
                feature_scales=(20.0, 10.0, 1.0, 5.0, 100.0, 4.0),
            )
            rows, cal, summary = self.scaler.scale_with_active_rule(self.dataset, ledger)
            self.assertEqual(cal.rule_version, "rule-v2-corridor")
            self.assertEqual(summary.rule_version, "rule-v2-corridor")
            self.assertTrue(all(r.rule_version == "rule-v2-corridor" for r in rows))
        finally:
            ledger.close()

    def test_rule_with_zero_scale_is_safely_clamped(self) -> None:
        ledger = LineLedgerService(":memory:")
        try:
            rule = ledger.register_rule_version(
                rule_version="rule-zero-scale",
                feature_offsets=(350.0, 50.0, 2.0, 0.0, 0.0, 28.0),
                feature_scales=(0.0, 10.0, 1.0, 0.0, 100.0, 4.0),
            )
            cal = self.scaler.calibration_from_rule(rule)
            self.assertTrue(cal.zero_variance_dims[0])
            self.assertTrue(cal.zero_variance_dims[3])
            scaled, _ = self.scaler.transform_batch(self.dataset[:3], cal)
            for row in scaled:
                self.assertEqual(row.features[0], 0.0)
                self.assertEqual(row.features[3], 0.0)
        finally:
            ledger.close()

    def test_empty_dataset_calibration_is_safe(self) -> None:
        cal = self.scaler.fit_shift_invariant_stats([])
        self.assertEqual(cal.valid_sample_count, 0)
        self.assertTrue(all(cal.zero_variance_dims))
        self.assertEqual(cal.scales, (1.0, 1.0, 1.0, 1.0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
