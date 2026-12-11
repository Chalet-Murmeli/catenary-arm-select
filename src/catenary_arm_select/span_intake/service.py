"""Intake service: validation, placeholder masking, window filtering, and slicing."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import replace
from typing import Iterable, Sequence

from .contracts import (
    ArmCandidate,
    IntakeSummary,
    IntakeValidationError,
    MicroSlice,
    PLACEHOLDER_SKU_PREFIXES,
    SENTINEL_GAUGE_VALUES,
    SpanWindowPolicy,
    VALID_BATCH_MODES,
)

CATALOG_SKUS: tuple[tuple[str, float, float, float], ...] = (
    ("ARM-350-AL70-A1", 0.92, 1.05, 29.5),
    ("ARM-350-AL70-B2", 0.86, 0.98, 28.0),
    ("ARM-350-TI55-C1", 0.95, 1.12, 31.5),
    ("ARM-300-ST60-D4", 0.78, 0.90, 26.0),
    ("ARM-350-AL80-E3", 0.89, 1.02, 30.0),
    ("ARM-250-ST50-F2", 0.71, 0.85, 24.5),
)


class SpanIntakeService:
    """Validates, filters, masks, and slices cantilever arm hardware candidates."""

    @staticmethod
    def is_sentinel_value(value: float) -> bool:
        return (not math.isfinite(value)) or (value in SENTINEL_GAUGE_VALUES)

    def normalize_candidate(self, candidate: ArmCandidate) -> ArmCandidate:
        if not candidate.span_query_id or not candidate.section_id:
            raise IntakeValidationError("span_query_id and section_id must not be empty")
        if candidate.survey_ts < 0 or not math.isfinite(candidate.section_weight):
            raise IntakeValidationError("survey_ts must be non-negative and section_weight finite")

        sku_upper = candidate.fitting_sku.upper()
        is_pad_sku = (
            candidate.is_placeholder_sku
            or not sku_upper
            or any(sku_upper.startswith(p) for p in PLACEHOLDER_SKU_PREFIXES)
            or candidate.section_weight == 0.0
        )
        if is_pad_sku:
            return replace(
                candidate,
                fitting_sku=candidate.fitting_sku or "PAD-EMPTY-SLOT",
                section_weight=0.0,
                is_placeholder_sku=True,
                suitability_score=0.0,
            )

        if candidate.section_weight < 0.0 or not math.isfinite(candidate.suitability_score):
            raise IntakeValidationError(f"invalid weight or suitability_score for {candidate.fitting_sku}")
        clamped_score = max(0.0, min(1.0, float(candidate.suitability_score)))
        return replace(candidate, suitability_score=clamped_score, is_placeholder_sku=False)

    def filter_window(
        self,
        candidates: Iterable[ArmCandidate],
        policy: SpanWindowPolicy | None = None,
    ) -> tuple[list[ArmCandidate], int, int]:
        active_policy = policy or SpanWindowPolicy()
        allowed_set = frozenset(active_policy.allowed_sections)
        kept: list[ArmCandidate] = []
        expired_count = 0
        section_filtered = 0

        for raw in candidates:
            if active_policy.drop_negative_weight and raw.section_weight < 0.0 and not raw.is_placeholder_sku:
                raise IntakeValidationError(f"negative section_weight rejected: {raw.fitting_sku}")
            item = self.normalize_candidate(raw)
            if allowed_set and item.section_id not in allowed_set:
                section_filtered += 1
                continue
            if active_policy.cutoff_ts is not None and not item.is_placeholder_sku:
                earliest = active_policy.cutoff_ts - active_policy.max_late_sec
                if item.survey_ts < earliest or item.survey_ts > active_policy.cutoff_ts:
                    expired_count += 1
                    continue
            kept.append(item)

        return kept, expired_count, section_filtered

    def compute_batch_digest(self, candidates: Sequence[ArmCandidate]) -> str:
        """Order-independent, placeholder-invariant SHA-256 digest of logical candidates."""
        active = sorted((c for c in candidates if not c.is_placeholder_sku), key=lambda c: c.canonical_key())
        hasher = hashlib.sha256()
        for item in active:
            row = {
                "q": item.span_query_id, "sku": item.fitting_sku, "sec": item.section_id,
                "ts": item.survey_ts, "w": round(item.section_weight, 10), "y": round(item.suitability_score, 10),
                "f": ["NAN" if not math.isfinite(v) else repr(float(v)) for v in item.feature_tuple()],
            }
            hasher.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
        return hasher.hexdigest()

    def slice_candidates(
        self,
        candidates: Sequence[ArmCandidate],
        mode: str = "micro_batch",
        batch_size: int = 4,
        seed: int = 42,
    ) -> list[MicroSlice]:
        if mode not in VALID_BATCH_MODES:
            raise IntakeValidationError(f"unsupported batch mode: {mode}")
        if batch_size < 1:
            raise IntakeValidationError("batch_size must be >= 1")
        if not candidates:
            return []

        items = list(candidates)
        if mode == "single":
            return [MicroSlice(idx, mode, item.section_id, (item,)) for idx, item in enumerate(items)]
        if mode == "full_section":
            return [MicroSlice(0, mode, "ALL", tuple(items))]
        if mode == "shuffled":
            shuffled = list(items)
            random.Random(seed).shuffle(shuffled)
            return [
                MicroSlice(idx, mode, f"SHUF-{idx}", tuple(shuffled[p : p + batch_size]))
                for idx, p in enumerate(range(0, len(shuffled), batch_size))
            ]
        if mode == "sharded":
            buckets: dict[str, list[ArmCandidate]] = {}
            for item in items:
                buckets.setdefault(item.section_id, []).append(item)
            slices: list[MicroSlice] = []
            for sec_id in sorted(buckets):
                sec_items = buckets[sec_id]
                for p in range(0, len(sec_items), batch_size):
                    slices.append(MicroSlice(len(slices), mode, sec_id, tuple(sec_items[p : p + batch_size])))
            return slices
        return [
            MicroSlice(idx, mode, f"MB-{idx}", tuple(items[p : p + batch_size]))
            for idx, p in enumerate(range(0, len(items), batch_size))
        ]

    def ingest(
        self,
        candidates: Iterable[ArmCandidate],
        mode: str = "micro_batch",
        batch_size: int = 4,
        policy: SpanWindowPolicy | None = None,
        seed: int = 42,
    ) -> tuple[list[MicroSlice], IntakeSummary]:
        raw_list = list(candidates)
        filtered, expired_count, section_filtered = self.filter_window(raw_list, policy=policy)
        slices = self.slice_candidates(filtered, mode=mode, batch_size=batch_size, seed=seed)
        placeholder_count = sum(1 for item in filtered if item.is_placeholder_sku)
        summary = IntakeSummary(
            total_received=len(raw_list),
            accepted_count=len(filtered) - placeholder_count,
            placeholder_count=placeholder_count,
            expired_count=expired_count,
            section_filtered_count=section_filtered,
            slice_count=len(slices),
            batch_digest=self.compute_batch_digest(filtered),
        )
        return slices, summary

    def build_corridor_dataset(
        self,
        num_queries: int = 6,
        skus_per_query: int = 4,
        sections: Sequence[str] = ("SEC-01", "SEC-02", "SEC-03"),
        placeholder_every: int = 0,
        base_ts: int = 1735689600,
        seed: int = 2025,
    ) -> list[ArmCandidate]:
        """Generate realistic deterministic high-speed railway catenary arm candidates."""
        rng = random.Random(seed)
        sku_pool = CATALOG_SKUS[: max(1, min(skus_per_query, len(CATALOG_SKUS)))]
        dataset: list[ArmCandidate] = []
        counter = 0

        for q_idx in range(num_queries):
            sec_id = sections[q_idx % len(sections)]
            query_id = f"SPAN-{sec_id}-K{100 + q_idx * 4:03d}"
            design_speed = 350.0 if q_idx % 3 != 2 else 300.0
            span_len = 45.0 + (q_idx % 5) * 4.2
            base_wind = 1.6 + (q_idx % 4) * 0.65
            base_ice = float((q_idx % 3) * 4.5)
            base_stagger = -220.0 + (q_idx % 6) * 85.0
            base_tension = 26.0 + (q_idx % 4) * 2.0

            for s_idx, (sku, base_fit, wind_factor, nominal_tension) in enumerate(sku_pool):
                jitter = (rng.random() - 0.5) * 0.04
                suit = max(0.05, min(0.99, round(base_fit - 0.03 * base_wind + jitter, 6)))
                dataset.append(
                    ArmCandidate(
                        query_id, sku, sec_id, design_speed, round(span_len + s_idx * 0.35, 4),
                        round(base_wind * wind_factor + s_idx * 0.12, 4),
                        round(base_ice + (s_idx % 2) * 1.5, 4),
                        round(base_stagger + (s_idx - 1.5) * 18.0, 4),
                        round(0.5 * (base_tension + nominal_tension), 4),
                        suit, round(0.85 + 0.15 * (q_idx % 3), 4), False, base_ts + q_idx * 120 + s_idx * 15,
                    )
                )
                counter += 1
                if placeholder_every > 0 and counter % placeholder_every == 0:
                    dataset.append(
                        ArmCandidate(
                            query_id, f"PAD-SLOT-{counter:04d}", sec_id, 9999.0, 999.0,
                            88.0, 77.0, 1200.0, 99.0, 0.99, 0.0, True, base_ts + q_idx * 120,
                        )
                    )
        return dataset
