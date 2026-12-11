"""Unit tests for cantilever_guard safety envelope checks and MAD outlier arbitration."""

from __future__ import annotations

import unittest
from dataclasses import replace

from catenary_arm_select.cantilever_guard import CantileverEnvelope, CantileverGuardService
from catenary_arm_select.load_scale import LoadScaleService
from catenary_arm_select.span_intake import SpanIntakeService


class TestCantileverGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SpanIntakeService()
        self.scaler = LoadScaleService()
        self.guard = CantileverGuardService(CantileverEnvelope())
        self.dataset = self.intake.build_corridor_dataset(num_queries=4, skus_per_query=3, seed=51)
        self.cal = self.scaler.fit_shift_invariant_stats(self.dataset)

    def test_overload_and_clearance_quarantine(self) -> None:
        wind_over = replace(self.dataset[0], fitting_sku="SKU-WIND-OV", wind_load_kn=8.2)
        stagger_over = replace(self.dataset[1], fitting_sku="SKU-STAG-OV", stagger_mm=-460.0)
        tension_low = replace(self.dataset[2], fitting_sku="SKU-TENS-LO", tension_kn=10.5)
        ice_over = replace(self.dataset[3], fitting_sku="SKU-ICE-OV", ice_thickness_mm=32.0)

        batch = [wind_over, stagger_over, tension_low, ice_over, *self.dataset[4:]]
        scaled, _ = self.scaler.transform_batch(batch, self.cal)
        report = self.guard.evaluate_batch(scaled)

        by_sku = {d.fitting_sku: d for d in report.decisions}
        self.assertEqual(by_sku["SKU-WIND-OV"].action, "QUARANTINE")
        self.assertEqual(by_sku["SKU-WIND-OV"].violation_kind, "WIND_LOAD_OVERLOAD")
        self.assertEqual(by_sku["SKU-STAG-OV"].action, "QUARANTINE")
        self.assertEqual(by_sku["SKU-STAG-OV"].violation_kind, "STAGGER_CLEARANCE_VIOLATION")
        self.assertEqual(by_sku["SKU-TENS-LO"].action, "QUARANTINE")
        self.assertEqual(by_sku["SKU-ICE-OV"].action, "QUARANTINE")
        self.assertEqual(report.quarantined_count, 4)

    def test_combined_bending_overload_quarantined(self) -> None:
        high_bend = replace(
            self.dataset[0],
            fitting_sku="SKU-BEND-OV",
            span_length_m=64.0,
            wind_load_kn=6.0,
            ice_thickness_mm=20.0,
        )
        scaled, _ = self.scaler.transform_batch([high_bend, *self.dataset[1:5]], self.cal)
        report = self.guard.evaluate_batch(scaled)
        by_sku = {d.fitting_sku: d for d in report.decisions}
        self.assertEqual(by_sku["SKU-BEND-OV"].action, "QUARANTINE")
        self.assertEqual(by_sku["SKU-BEND-OV"].violation_kind, "COMBINED_BENDING_OVERLOAD")

    def test_mad_outlier_receives_downweight_not_quarantine(self) -> None:
        tight_cluster = [
            replace(self.dataset[i], span_length_m=48.0, wind_load_kn=2.0 + 0.05 * (i % 3), ice_thickness_mm=2.0)
            for i in range(8)
        ]
        soft_outlier = replace(
            self.dataset[8],
            fitting_sku="SKU-SOFT-OUT",
            span_length_m=58.0,
            wind_load_kn=5.8,
            ice_thickness_mm=8.0,
        )
        batch = [*tight_cluster, soft_outlier]
        scaled, _ = self.scaler.transform_batch(batch, self.cal)
        report = self.guard.evaluate_batch(scaled, enable_mad_filter=True)
        by_sku = {d.fitting_sku: d for d in report.decisions}
        self.assertEqual(by_sku["SKU-SOFT-OUT"].action, "DOWNWEIGHT")
        self.assertTrue(by_sku["SKU-SOFT-OUT"].is_eligible_for_ranking)
        self.assertAlmostEqual(by_sku["SKU-SOFT-OUT"].weight_factor, 0.25)

    def test_excessive_gauge_sentinels_quarantined(self) -> None:
        bad_sensor = replace(
            self.dataset[0],
            fitting_sku="SKU-BAD-SENSOR",
            wind_load_kn=-999.0,
            tension_kn=99999.0,
        )
        scaled, _ = self.scaler.transform_batch([bad_sensor, *self.dataset[1:4]], self.cal)
        report = self.guard.evaluate_batch(scaled)
        by_sku = {d.fitting_sku: d for d in report.decisions}
        self.assertEqual(by_sku["SKU-BAD-SENSOR"].action, "QUARANTINE")
        self.assertEqual(by_sku["SKU-BAD-SENSOR"].violation_kind, "EXCESSIVE_GAUGE_SENTINELS")

    def test_guard_evaluation_is_order_independent(self) -> None:
        scaled_fwd, _ = self.scaler.transform_batch(self.dataset, self.cal)
        scaled_rev, _ = self.scaler.transform_batch(list(reversed(self.dataset)), self.cal)
        rep_fwd = self.guard.evaluate_batch(scaled_fwd)
        rep_rev = self.guard.evaluate_batch(scaled_rev)
        self.assertEqual(rep_fwd.weight_factors, rep_rev.weight_factors)
        self.assertEqual(rep_fwd.quarantined_keys, rep_rev.quarantined_keys)

    def test_placeholder_slots_do_not_inflate_quarantine_ratio(self) -> None:
        pad = replace(self.dataset[0], fitting_sku="PAD-01", is_placeholder_sku=True, section_weight=0.0)
        scaled, _ = self.scaler.transform_batch([pad, *self.dataset[:4]], self.cal)
        report = self.guard.evaluate_batch(scaled)
        self.assertEqual(report.placeholder_count, 1)
        self.assertEqual(report.quarantine_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
