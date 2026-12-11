"""Data contracts for parity replay, rollback isolation replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParityReplayReport:
    """Comparison of weights, bias, and Top-K rankings across all five execution modes."""

    baseline_mode: str
    modes_checked: tuple[str, ...]
    max_weight_diff: float
    max_bias_diff: float
    max_score_diff: float
    rankings_identical: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_mode": self.baseline_mode,
            "modes_checked": list(self.modes_checked),
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_score_diff": self.max_score_diff,
            "rankings_identical": self.rankings_identical,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True)
class InvarianceReplayReport:
    """Verification metrics for placeholder zero-leakage, shift invariance, and sentinels."""

    placeholder_weight_diff: float
    placeholder_bias_diff: float
    shift_max_feature_diff: float
    zero_variance_finite: bool
    sentinel_isolated_count: int
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "placeholder_weight_diff": self.placeholder_weight_diff,
            "placeholder_bias_diff": self.placeholder_bias_diff,
            "shift_max_feature_diff": self.shift_max_feature_diff,
            "zero_variance_finite": self.zero_variance_finite,
            "sentinel_isolated_count": self.sentinel_isolated_count,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True)
class RollbackReplayReport:
    """Verification outcome for optimistic locking, retraction, and rollback dirty-state isolation."""

    stale_lock_rejected: bool
    rolled_back_versions: tuple[str, ...]
    rolled_back_commits: int
    restored_weights_exact: bool
    retraction_restored_clean: bool
    post_rollback_isolated: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "stale_lock_rejected": self.stale_lock_rejected,
            "rolled_back_versions": list(self.rolled_back_versions),
            "rolled_back_commits": self.rolled_back_commits,
            "restored_weights_exact": self.restored_weights_exact,
            "retraction_restored_clean": self.retraction_restored_clean,
            "post_rollback_isolated": self.post_rollback_isolated,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput and bounded-memory tracemalloc metrics for streaming micro-batch folding."""

    total_items: int
    num_batches: int
    valid_items: int
    elapsed_ms: float
    items_per_sec: float
    peak_memory_kb: float
    current_memory_kb: float
    memory_bounded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "num_batches": self.num_batches,
            "valid_items": self.valid_items,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 1),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "current_memory_kb": round(self.current_memory_kb, 2),
            "memory_bounded": self.memory_bounded,
        }
