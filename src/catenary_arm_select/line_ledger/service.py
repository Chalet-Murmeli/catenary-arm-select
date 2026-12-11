"""SQLite WAL ledger implementation for versioned catenary selection state."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from fractions import Fraction
from typing import Sequence

from catenary_arm_select.span_intake.contracts import FEATURE_FIELDS

from .contracts import (
    BlockedFittingRecord,
    IdempotencyConflict,
    LedgerError,
    OptimisticLockConflict,
    RollbackResult,
    ScorerCheckpoint,
    SectionCommitRecord,
    SelectionRuleVersion,
)

DEFAULT_OFFSETS: tuple[float, ...] = (325.0, 50.0, 2.5, 5.0, 0.0, 27.5)
DEFAULT_SCALES: tuple[float, ...] = (25.0, 8.0, 1.2, 6.0, 140.0, 3.5)
DEFAULT_WEIGHTS: tuple[float, ...] = (0.12, -0.08, -0.22, -0.15, -0.05, 0.18)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS selection_rule_versions ("
    "rule_version TEXT PRIMARY KEY, version_order INTEGER NOT NULL, line_corridor TEXT NOT NULL, "
    "feature_offsets_json TEXT NOT NULL, feature_scales_json TEXT NOT NULL, regularization_l2 REAL NOT NULL, "
    "clip_norm REAL NOT NULL, step_rate REAL NOT NULL, decay_factor REAL NOT NULL, status TEXT NOT NULL, "
    "created_ts INTEGER NOT NULL, lock_revision INTEGER NOT NULL, parent_version TEXT);"
    "CREATE TABLE IF NOT EXISTS scorer_checkpoints ("
    "checkpoint_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, commit_seq INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, grad_norm REAL NOT NULL, effective_count INTEGER NOT NULL, "
    "weight_sum REAL NOT NULL, state_hash TEXT NOT NULL, created_ts INTEGER NOT NULL, is_active INTEGER NOT NULL, "
    "FOREIGN KEY (rule_version) REFERENCES selection_rule_versions(rule_version));"
    "CREATE TABLE IF NOT EXISTS section_commit_log ("
    "commit_key TEXT PRIMARY KEY, section_id TEXT NOT NULL, rule_version TEXT NOT NULL, "
    "batch_digest TEXT NOT NULL, candidate_count INTEGER NOT NULL, valid_count INTEGER NOT NULL, "
    "status TEXT NOT NULL, delta_weights_json TEXT NOT NULL, delta_bias REAL NOT NULL, "
    "committed_ts INTEGER NOT NULL, retracted_ts INTEGER, "
    "FOREIGN KEY (rule_version) REFERENCES selection_rule_versions(rule_version));"
    "CREATE TABLE IF NOT EXISTS blocked_fittings ("
    "block_id TEXT PRIMARY KEY, span_query_id TEXT NOT NULL, fitting_sku TEXT NOT NULL, "
    "section_id TEXT NOT NULL, rule_version TEXT NOT NULL, violation_kind TEXT NOT NULL, "
    "action TEXT NOT NULL, penalty_factor REAL NOT NULL, metric_value REAL NOT NULL, "
    "threshold_value REAL NOT NULL, recorded_ts INTEGER NOT NULL, "
    "FOREIGN KEY (rule_version) REFERENCES selection_rule_versions(rule_version));"
)


def _compute_state_hash(rule_version: str, commit_seq: int, weights: Sequence[float], bias: float) -> str:
    payload = json.dumps(
        {"v": rule_version, "s": commit_seq, "w": [round(float(w), 12) for w in weights], "b": round(float(bias), 12)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class LineLedgerService:
    """Thread-safe SQLite WAL persistence ledger for rules, checkpoints, and commits."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA busy_timeout = 3000;")
            self._conn.executescript(_SCHEMA_SQL)
        self.bootstrap_default_rule()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> SelectionRuleVersion:
        return SelectionRuleVersion(
            row["rule_version"], row["line_corridor"],
            tuple(float(v) for v in json.loads(row["feature_offsets_json"])),
            tuple(float(v) for v in json.loads(row["feature_scales_json"])),
            float(row["regularization_l2"]), float(row["clip_norm"]), float(row["step_rate"]),
            float(row["decay_factor"]), row["status"], int(row["created_ts"]),
            int(row["lock_revision"]), row["parent_version"], int(row["version_order"]),
        )

    @staticmethod
    def _row_to_ckpt(row: sqlite3.Row) -> ScorerCheckpoint:
        return ScorerCheckpoint(
            row["checkpoint_id"], row["rule_version"], int(row["commit_seq"]),
            tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]),
            float(row["grad_norm"]), int(row["effective_count"]), float(row["weight_sum"]),
            row["state_hash"], int(row["created_ts"]), bool(row["is_active"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> SectionCommitRecord:
        ret_ts = None if row["retracted_ts"] is None else int(row["retracted_ts"])
        return SectionCommitRecord(
            row["commit_key"], row["section_id"], row["rule_version"], row["batch_digest"],
            int(row["candidate_count"]), int(row["valid_count"]), row["status"],
            tuple(float(v) for v in json.loads(row["delta_weights_json"])),
            float(row["delta_bias"]), int(row["committed_ts"]), ret_ts,
        )

    @staticmethod
    def _row_to_block(row: sqlite3.Row) -> BlockedFittingRecord:
        return BlockedFittingRecord(
            row["block_id"], row["span_query_id"], row["fitting_sku"], row["section_id"],
            row["rule_version"], row["violation_kind"], row["action"], float(row["penalty_factor"]),
            float(row["metric_value"]), float(row["threshold_value"]), int(row["recorded_ts"]),
        )

    def bootstrap_default_rule(self) -> SelectionRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM selection_rule_versions WHERE status = 'ACTIVE' LIMIT 1").fetchone()
            if row is not None:
                return self._row_to_rule(row)
            return self.register_rule_version("rule-v1", "JINGHU-350")

    def register_rule_version(
        self,
        rule_version: str,
        line_corridor: str = "JINGHU-350",
        feature_offsets: Sequence[float] = DEFAULT_OFFSETS,
        feature_scales: Sequence[float] = DEFAULT_SCALES,
        regularization_l2: float = 0.01,
        clip_norm: float = 1.5,
        step_rate: float = 0.12,
        decay_factor: float = 0.08,
        initial_weights: Sequence[float] | None = None,
        initial_bias: float = 0.5,
    ) -> SelectionRuleVersion:
        weights = tuple(float(w) for w in (initial_weights or DEFAULT_WEIGHTS))
        if len(feature_offsets) != len(FEATURE_FIELDS) or len(feature_scales) != len(FEATURE_FIELDS) or len(weights) != len(FEATURE_FIELDS):
            raise LedgerError("rule vector lengths must match feature dimensionality")
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                prev = self._conn.execute("SELECT rule_version FROM selection_rule_versions WHERE status = 'ACTIVE' LIMIT 1").fetchone()
                next_order = int(self._conn.execute("SELECT COALESCE(MAX(version_order), 0) FROM selection_rule_versions").fetchone()[0]) + 1
                if prev is not None:
                    self._conn.execute("UPDATE selection_rule_versions SET status = 'SUPERSEDED' WHERE status = 'ACTIVE'")
                    self._conn.execute("UPDATE scorer_checkpoints SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO selection_rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, 1, ?)",
                    (rule_version, next_order, line_corridor, json.dumps(list(feature_offsets)), json.dumps(list(feature_scales)),
                     float(regularization_l2), float(clip_norm), float(step_rate), float(decay_factor), now_ts, prev["rule_version"] if prev else None),
                )
                ckpt_id = f"{rule_version}:ckpt:0"
                sh = _compute_state_hash(rule_version, 0, weights, initial_bias)
                self._conn.execute(
                    "INSERT INTO scorer_checkpoints VALUES (?, ?, 0, ?, ?, 0.0, 0, 0.0, ?, ?, 1)",
                    (ckpt_id, rule_version, json.dumps(list(weights)), float(initial_bias), sh, now_ts),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_active_rule()

    def get_active_rule(self) -> SelectionRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM selection_rule_versions WHERE status = 'ACTIVE' ORDER BY version_order DESC LIMIT 1").fetchone()
            if row is None:
                raise LedgerError("no active selection rule version found")
            return self._row_to_rule(row)

    def list_rules(self) -> list[SelectionRuleVersion]:
        with self._lock:
            return [self._row_to_rule(r) for r in self._conn.execute("SELECT * FROM selection_rule_versions ORDER BY version_order ASC").fetchall()]

    def get_active_checkpoint(self, rule_version: str | None = None) -> ScorerCheckpoint:
        with self._lock:
            if rule_version is None:
                row = self._conn.execute("SELECT * FROM scorer_checkpoints WHERE is_active = 1 ORDER BY commit_seq DESC LIMIT 1").fetchone()
            else:
                row = self._conn.execute("SELECT * FROM scorer_checkpoints WHERE rule_version = ? ORDER BY commit_seq DESC LIMIT 1", (rule_version,)).fetchone()
            if row is None:
                raise LedgerError(f"no scorer checkpoint found for rule_version={rule_version}")
            return self._row_to_ckpt(row)

    def commit_section_update(
        self,
        commit_key: str,
        section_id: str,
        rule_version: str,
        expected_lock_revision: int,
        batch_digest: str,
        candidate_count: int,
        valid_count: int,
        new_weights: Sequence[float],
        new_bias: float,
        delta_weights: Sequence[float],
        delta_bias: float,
        grad_norm: float,
        effective_count: int,
        weight_sum: float,
        blocked_events: Sequence[BlockedFittingRecord] = (),
    ) -> tuple[SectionCommitRecord, ScorerCheckpoint, bool]:
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM section_commit_log WHERE commit_key = ?", (commit_key,)).fetchone()
                if existing is not None:
                    if existing["batch_digest"] != batch_digest:
                        raise IdempotencyConflict(f"commit_key={commit_key} already committed with different batch_digest")
                    ckpt_row = self._conn.execute(
                        "SELECT * FROM scorer_checkpoints WHERE rule_version = ? ORDER BY is_active DESC, commit_seq DESC LIMIT 1",
                        (existing["rule_version"],),
                    ).fetchone()
                    self._conn.execute("COMMIT")
                    return self._row_to_commit(existing), self._row_to_ckpt(ckpt_row), True

                active = self._conn.execute("SELECT * FROM selection_rule_versions WHERE status = 'ACTIVE' LIMIT 1").fetchone()
                if active is None or active["rule_version"] != rule_version:
                    raise OptimisticLockConflict(f"rule version mismatch: expected {rule_version}, active is {active['rule_version'] if active else 'NONE'}")
                if int(active["lock_revision"]) != int(expected_lock_revision):
                    raise OptimisticLockConflict(f"stale lock_revision={expected_lock_revision}, active is {active['lock_revision']}")

                prev_seq = int(self._conn.execute("SELECT COALESCE(MAX(commit_seq), 0) FROM scorer_checkpoints WHERE rule_version = ?", (rule_version,)).fetchone()[0])
                next_seq = prev_seq + 1
                self._conn.execute("UPDATE selection_rule_versions SET lock_revision = lock_revision + 1 WHERE rule_version = ?", (rule_version,))
                self._conn.execute("UPDATE scorer_checkpoints SET is_active = 0 WHERE rule_version = ?", (rule_version,))

                ckpt_id = f"{rule_version}:ckpt:{next_seq}"
                sh = _compute_state_hash(rule_version, next_seq, new_weights, new_bias)
                self._conn.execute(
                    "INSERT INTO scorer_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (ckpt_id, rule_version, next_seq, json.dumps([float(w) for w in new_weights]), float(new_bias),
                     float(grad_norm), int(effective_count), float(weight_sum), sh, now_ts),
                )
                self._conn.execute(
                    "INSERT INTO section_commit_log VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?, NULL)",
                    (commit_key, section_id, rule_version, batch_digest, int(candidate_count), int(valid_count),
                     json.dumps([float(d) for d in delta_weights]), float(delta_bias), now_ts),
                )
                for ev in blocked_events:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO blocked_fittings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (ev.block_id, ev.span_query_id, ev.fitting_sku, ev.section_id, rule_version,
                         ev.violation_kind, ev.action, float(ev.penalty_factor), float(ev.metric_value), float(ev.threshold_value), int(ev.recorded_ts)),
                    )
                commit_row = self._conn.execute("SELECT * FROM section_commit_log WHERE commit_key = ?", (commit_key,)).fetchone()
                ckpt_row = self._conn.execute("SELECT * FROM scorer_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_commit(commit_row), self._row_to_ckpt(ckpt_row), False
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_section(self, commit_key: str) -> ScorerCheckpoint:
        """Retract a committed section and rebuild a clean active checkpoint from surviving deltas."""
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute("SELECT * FROM section_commit_log WHERE commit_key = ?", (commit_key,)).fetchone()
                if target is None:
                    raise LedgerError(f"commit_key not found: {commit_key}")
                rule_version = target["rule_version"]
                self._conn.execute("UPDATE section_commit_log SET status = 'RETRACTED', retracted_ts = ? WHERE commit_key = ?", (now_ts, commit_key))
                base_ckpt = self._conn.execute("SELECT * FROM scorer_checkpoints WHERE rule_version = ? AND commit_seq = 0 LIMIT 1", (rule_version,)).fetchone()
                if base_ckpt is None:
                    raise LedgerError(f"missing baseline checkpoint for {rule_version}")

                weights_acc = [Fraction(float(w)) for w in json.loads(base_ckpt["weights_json"])]
                bias_acc = Fraction(float(base_ckpt["bias"]))
                surviving = self._conn.execute(
                    "SELECT * FROM section_commit_log WHERE rule_version = ? AND status = 'COMMITTED' ORDER BY committed_ts ASC, commit_key ASC",
                    (rule_version,),
                ).fetchall()
                total_valid = 0
                for row in surviving:
                    for idx, delta in enumerate(json.loads(row["delta_weights_json"])):
                        weights_acc[idx] += Fraction(float(delta))
                    bias_acc += Fraction(float(row["delta_bias"]))
                    total_valid += int(row["valid_count"])

                next_seq = int(self._conn.execute("SELECT COALESCE(MAX(commit_seq), 0) FROM scorer_checkpoints WHERE rule_version = ?", (rule_version,)).fetchone()[0]) + 1
                rebuilt_w, rebuilt_b = [float(v) for v in weights_acc], float(bias_acc)
                self._conn.execute("UPDATE scorer_checkpoints SET is_active = 0 WHERE rule_version = ?", (rule_version,))
                ckpt_id = f"{rule_version}:ckpt:{next_seq}"
                sh = _compute_state_hash(rule_version, next_seq, rebuilt_w, rebuilt_b)
                self._conn.execute(
                    "INSERT INTO scorer_checkpoints VALUES (?, ?, ?, ?, ?, 0.0, ?, ?, ?, ?, 1)",
                    (ckpt_id, rule_version, next_seq, json.dumps(rebuilt_w), rebuilt_b, total_valid, float(total_valid), sh, now_ts),
                )
                self._conn.execute("UPDATE selection_rule_versions SET lock_revision = lock_revision + 1 WHERE rule_version = ?", (rule_version,))
                ckpt_row = self._conn.execute("SELECT * FROM scorer_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_ckpt(ckpt_row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_rule(self, target_rule_version: str, reason: str = "operator rollback") -> RollbackResult:
        """Atomically restore an earlier rule version and isolate all newer versions/commits."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute("SELECT * FROM selection_rule_versions WHERE rule_version = ?", (target_rule_version,)).fetchone()
                if target is None:
                    raise LedgerError(f"target rule version not found: {target_rule_version}")
                target_order = int(target["version_order"])
                newer_versions = tuple(
                    r["rule_version"]
                    for r in self._conn.execute("SELECT rule_version FROM selection_rule_versions WHERE version_order > ? ORDER BY version_order ASC", (target_order,)).fetchall()
                )
                rolled_back_commits = 0
                if newer_versions:
                    ph = ",".join("?" for _ in newer_versions)
                    rolled_back_commits = self._conn.execute(f"UPDATE section_commit_log SET status = 'ROLLED_BACK' WHERE rule_version IN ({ph})", newer_versions).rowcount
                    self._conn.execute(f"UPDATE selection_rule_versions SET status = 'ROLLED_BACK' WHERE rule_version IN ({ph})", newer_versions)

                self._conn.execute("UPDATE scorer_checkpoints SET is_active = 0")
                self._conn.execute("UPDATE selection_rule_versions SET status = 'SUPERSEDED' WHERE version_order < ?", (target_order,))
                self._conn.execute("UPDATE selection_rule_versions SET status = 'ACTIVE', lock_revision = lock_revision + 1 WHERE rule_version = ?", (target_rule_version,))
                restore_ckpt = self._conn.execute("SELECT * FROM scorer_checkpoints WHERE rule_version = ? ORDER BY commit_seq DESC LIMIT 1", (target_rule_version,)).fetchone()
                if restore_ckpt is None:
                    raise LedgerError(f"no checkpoint available for {target_rule_version}")
                self._conn.execute("UPDATE scorer_checkpoints SET is_active = 1 WHERE checkpoint_id = ?", (restore_ckpt["checkpoint_id"],))
                restored_rule = self._conn.execute("SELECT * FROM selection_rule_versions WHERE rule_version = ?", (target_rule_version,)).fetchone()
                restored_ckpt = self._conn.execute("SELECT * FROM scorer_checkpoints WHERE checkpoint_id = ?", (restore_ckpt["checkpoint_id"],)).fetchone()
                self._conn.execute("COMMIT")
                return RollbackResult(self._row_to_rule(restored_rule), self._row_to_ckpt(restored_ckpt), newer_versions, rolled_back_commits, reason)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_commits(self, section_id: str | None = None, limit: int = 50) -> list[SectionCommitRecord]:
        with self._lock:
            if section_id:
                rows = self._conn.execute("SELECT * FROM section_commit_log WHERE section_id = ? ORDER BY committed_ts DESC, commit_key DESC LIMIT ?", (section_id, int(limit))).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM section_commit_log ORDER BY committed_ts DESC, commit_key DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def list_blocked_fittings(self, section_id: str | None = None, limit: int = 50) -> list[BlockedFittingRecord]:
        with self._lock:
            if section_id:
                rows = self._conn.execute("SELECT * FROM blocked_fittings WHERE section_id = ? ORDER BY recorded_ts DESC, block_id DESC LIMIT ?", (section_id, int(limit))).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM blocked_fittings ORDER BY recorded_ts DESC, block_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row_to_block(r) for r in rows]
