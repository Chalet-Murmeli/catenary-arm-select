"""End-to-end parity verifier, concurrent rollback fault replay, and tracemalloc benchmark."""

from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import replace
from typing import Any, Sequence

from catenary_arm_select.arm_scorer.contracts import ScorerConfig, ScorerState
from catenary_arm_select.arm_scorer.service import ArmScorerService
from catenary_arm_select.fitting_fold.contracts import GradientFoldState
from catenary_arm_select.fitting_fold.service import FittingFoldService
from catenary_arm_select.line_ledger.contracts import OptimisticLockConflict
from catenary_arm_select.line_ledger.service import LineLedgerService
from catenary_arm_select.load_scale.service import LoadScaleService
from catenary_arm_select.select_audit.service import SelectAuditService
from catenary_arm_select.span_intake.contracts import ArmCandidate, VALID_BATCH_MODES
from catenary_arm_select.span_intake.service import SpanIntakeService

from .contracts import (
    BenchmarkReport,
    InvarianceReplayReport,
    ParityReplayReport,
    RollbackReplayReport,
)


class SpanReplayService:
    """Runs deterministic parity checks, rollback fault replays, and memory benchmarks."""

    def __init__(self) -> None:
        self._intake = SpanIntakeService()
        self._scaler = LoadScaleService()
        self._fold = FittingFoldService()
        self._scorer = ArmScorerService(self._fold)

    def verify_five_mode_parity(
        self,
        candidates: Sequence[ArmCandidate] | None = None,
        batch_size: int = 4,
        top_k: int = 3,
        seed: int = 2025,
    ) -> ParityReplayReport:
        """Verify bit-stable parity across single, micro_batch, full_section, shuffled, sharded."""
        dataset = (
            list(candidates)
            if candidates is not None
            else self._intake.build_corridor_dataset(num_queries=8, skus_per_query=4, placeholder_every=5, seed=seed)
        )
        outcomes = {}
        for mode in VALID_BATCH_MODES:
            ledger = LineLedgerService(":memory:")
            try:
                outcomes[mode] = SelectAuditService(ledger=ledger).execute_selection(
                    f"parity-{mode}", "SEC-ALL", dataset, mode=mode, batch_size=batch_size, top_k=top_k, seed=seed
                )
            finally:
                ledger.close()

        base = outcomes["full_section"]
        max_w_diff = max_b_diff = max_s_diff = 0.0
        rankings_match = True
        for mode in VALID_BATCH_MODES:
            cur = outcomes[mode]
            max_w_diff = max(max_w_diff, *(abs(bw - cw) for bw, cw in zip(base.weights, cur.weights)))
            max_b_diff = max(max_b_diff, abs(base.bias - cur.bias))
            if list(base.rankings.keys()) != list(cur.rankings.keys()):
                rankings_match = False
                continue
            for qid, base_rows in base.rankings.items():
                cur_rows = cur.rankings[qid]
                if [r.fitting_sku for r in base_rows] != [r.fitting_sku for r in cur_rows]:
                    rankings_match = False
                for br, cr in zip(base_rows, cur_rows):
                    max_s_diff = max(max_s_diff, abs(br.predicted_score - cr.predicted_score))

        passed = max_w_diff == 0.0 and max_b_diff == 0.0 and max_s_diff == 0.0 and rankings_match
        return ParityReplayReport("full_section", VALID_BATCH_MODES, max_w_diff, max_b_diff, max_s_diff, rankings_match, passed)

    def verify_placeholder_and_shift_invariance(self, seed: int = 2025) -> InvarianceReplayReport:
        """Verify placeholder zero-contribution, +1e9 shift invariance, and sentinel/zero-var guards."""
        clean_data = self._intake.build_corridor_dataset(num_queries=6, skus_per_query=4, placeholder_every=0, seed=seed)
        padded_data = list(clean_data) + [
            ArmCandidate(
                clean_data[i].span_query_id, f"PAD-INJECT-{i}", clean_data[i].section_id,
                50000.0, 9999.0, 999.0, 888.0, 7777.0, 666.0, 1.0, 0.0, True, clean_data[i].survey_ts,
            )
            for i in range(6)
        ]

        ledger_a, ledger_b = LineLedgerService(":memory:"), LineLedgerService(":memory:")
        try:
            out_clean = SelectAuditService(ledger_a).execute_selection("inv-clean", "SEC-01", clean_data)
            out_padded = SelectAuditService(ledger_b).execute_selection("inv-padded", "SEC-01", padded_data)
        finally:
            ledger_a.close()
            ledger_b.close()

        pad_w_diff = max(abs(a - b) for a, b in zip(out_clean.weights, out_padded.weights))
        pad_b_diff = abs(out_clean.bias - out_padded.bias)

        big_shift = 1_000_000_000.0
        shifted_data = [
            replace(c, design_speed_kmh=c.design_speed_kmh + big_shift, stagger_mm=c.stagger_mm + big_shift)
            for c in clean_data
        ]
        scaled_orig, _ = self._scaler.transform_batch(clean_data, self._scaler.fit_shift_invariant_stats(clean_data))
        scaled_shift, _ = self._scaler.transform_batch(shifted_data, self._scaler.fit_shift_invariant_stats(shifted_data))
        shift_diff = max(abs(vo - vs) for ro, rs in zip(scaled_orig, scaled_shift) for vo, vs in zip(ro.features, rs.features))

        const_and_sentinel = [
            replace(c, design_speed_kmh=350.0, wind_load_kn=-999.0 if i == 0 else c.wind_load_kn)
            for i, c in enumerate(clean_data[:6])
        ]
        scaled_const, scale_summary = self._scaler.transform_batch(
            const_and_sentinel, self._scaler.fit_shift_invariant_stats(const_and_sentinel)
        )
        all_finite = all(math.isfinite(v) for row in scaled_const for v in row.features)
        zero_var_zero = all(row.features[0] == 0.0 for row in scaled_const if row.valid_mask)
        passed = pad_w_diff == 0.0 and pad_b_diff == 0.0 and shift_diff <= 1e-6 and all_finite and zero_var_zero and scale_summary.sentinel_fields_isolated == 1
        return InvarianceReplayReport(pad_w_diff, pad_b_diff, shift_diff, all_finite and zero_var_zero, scale_summary.sentinel_fields_isolated, passed)

    def verify_concurrent_rollback_isolation(self) -> RollbackReplayReport:
        """Simulate rule upgrade, optimistic-lock race, retraction, and rollback isolation."""
        ledger = LineLedgerService(":memory:")
        try:
            audit = SelectAuditService(ledger=ledger)
            sec1 = self._intake.build_corridor_dataset(num_queries=4, sections=("SEC-01",), seed=101)
            sec2 = self._intake.build_corridor_dataset(num_queries=4, sections=("SEC-02",), seed=202)
            sec3 = self._intake.build_corridor_dataset(num_queries=4, sections=("SEC-03",), seed=303)

            res1 = audit.execute_selection("c-v1-s1", "SEC-01", sec1)
            res2 = audit.execute_selection("c-v1-s2", "SEC-02", sec2)
            stale_rev = res1.lock_revision

            retracted = audit.retract_section("c-v1-s2")
            retraction_clean = all(abs(a - b) <= 1e-12 for a, b in zip(retracted.weights, res1.weights)) and abs(retracted.bias - res1.bias) <= 1e-12

            ledger.register_rule_version(
                "rule-v2", "JINGHU-350-EXPERIMENTAL", (310.0, 48.0, 2.0, 4.0, 0.0, 26.0),
                (20.0, 6.0, 1.0, 5.0, 120.0, 3.0), step_rate=0.25,
                initial_weights=(0.4, -0.3, -0.5, -0.4, -0.1, 0.45), initial_bias=0.2,
            )
            audit.execute_selection("c-v2-s3", "SEC-03", sec3)

            stale_rejected = False
            try:
                audit.execute_selection("c-stale-race", "SEC-01", sec1, expected_rule_version="rule-v1", expected_lock_revision=stale_rev)
            except OptimisticLockConflict:
                stale_rejected = True

            rb = audit.rollback_rule("rule-v1", reason="isolate noisy experimental rule-v2")
            restored_exact = (
                rb.restored_rule.rule_version == "rule-v1"
                and all(abs(a - b) <= 1e-12 for a, b in zip(rb.restored_checkpoint.weights, res1.weights))
                and abs(rb.restored_checkpoint.bias - res1.bias) <= 1e-12
            )
            res_after = audit.execute_selection("c-v1-post-rb", "SEC-03", sec3)
            post_isolated = res_after.rule_version == "rule-v1" and res_after.audit_status == "COMMITTED" and res2.commit_key != res_after.commit_key
            passed = stale_rejected and restored_exact and retraction_clean and post_isolated and "rule-v2" in rb.rolled_back_versions and rb.rolled_back_commits == 1
            return RollbackReplayReport(stale_rejected, rb.rolled_back_versions, rb.rolled_back_commits, restored_exact, retraction_clean, post_isolated, passed)
        finally:
            ledger.close()

    def run_streaming_memory_benchmark(self, total_items: int = 600, num_batches: int = 30, seed: int = 2025) -> BenchmarkReport:
        """Stream micro-batches through O(1)-state exact folding under tracemalloc."""
        total = max(1, int(total_items))
        batches = max(1, min(int(num_batches), total))
        per_batch = max(1, total // batches)
        ledger = LineLedgerService(":memory:")
        try:
            rule = ledger.get_active_rule()
            ckpt = ledger.get_active_checkpoint(rule.rule_version)
            calibration = self._scaler.calibration_from_rule(rule)
            state = ScorerState(ckpt.weights, ckpt.bias, ckpt.commit_seq)
            cfg = ScorerConfig(rule.regularization_l2, rule.clip_norm, rule.step_rate, rule.decay_factor)

            tracemalloc.start()
            t0 = time.perf_counter()
            running_fold = GradientFoldState.empty()
            processed = 0

            for b_idx in range(batches):
                remaining = total - processed
                if remaining <= 0:
                    break
                cur_n = remaining if b_idx == batches - 1 else min(per_batch, remaining)
                chunk = self._intake.build_corridor_dataset(
                    num_queries=max(1, (cur_n + 3) // 4), skus_per_query=4,
                    sections=(f"SEC-{(b_idx % 4) + 1:02d}",), base_ts=1735689600 + b_idx * 1000, seed=seed + b_idx,
                )[:cur_n]
                scaled_chunk, _ = self._scaler.transform_batch(chunk, calibration)
                part = self._fold.fold_gradient_slice(scaled_chunk, state.weights, state.bias)
                running_fold = self._fold.merge_gradient_states((running_fold, part))
                processed += len(chunk)

            reduced = self._fold.finalize_gradient_state(running_fold, state.weights, regularization_l2=cfg.regularization_l2)
            self._scorer.apply_step_update(state, reduced, cfg)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            current_bytes, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            peak_kb, current_kb = peak_bytes / 1024.0, current_bytes / 1024.0
            items_per_sec = (processed / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            return BenchmarkReport(processed, batches, reduced.valid_count, elapsed_ms, items_per_sec, peak_kb, current_kb, peak_kb < 4096.0)
        finally:
            ledger.close()

    def run_full_fault_replay(self) -> dict[str, Any]:
        """Run all parity, invariance, and rollback isolation fault-replay checks."""
        parity = self.verify_five_mode_parity()
        invariance = self.verify_placeholder_and_shift_invariance()
        rollback = self.verify_concurrent_rollback_isolation()
        return {
            "all_passed": parity.all_passed and invariance.all_passed and rollback.all_passed,
            "five_mode_parity": parity.to_dict(),
            "invariance": invariance.to_dict(),
            "rollback_isolation": rollback.to_dict(),
        }
