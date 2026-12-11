"""Command-line entry point for catenary cantilever arm selection diagnostics and API server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from catenary_arm_select.http_api import create_http_server
from catenary_arm_select.line_ledger import LineLedgerService
from catenary_arm_select.select_audit import SelectAuditService
from catenary_arm_select.span_intake import SpanIntakeService
from catenary_arm_select.span_replay import SpanReplayService


def run_demo() -> dict[str, Any]:
    """Run an end-to-end multi-section selection demonstration on an in-memory WAL ledger."""
    intake = SpanIntakeService()
    ledger = LineLedgerService(":memory:")
    try:
        audit = SelectAuditService(ledger=ledger)
        dataset = intake.build_corridor_dataset(
            num_queries=6,
            skus_per_query=4,
            sections=("SEC-01", "SEC-02", "SEC-03"),
            placeholder_every=6,
            seed=2025,
        )
        outcome = audit.execute_selection(
            commit_key="demo-jinghu-001",
            section_id="SEC-ALL",
            candidates=dataset,
            mode="micro_batch",
            batch_size=4,
            top_k=3,
        )
        return {
            "command": "demo",
            "audit_status": outcome.audit_status,
            "rule_version": outcome.rule_version,
            "checkpoint_seq": outcome.checkpoint_seq,
            "weights": [round(w, 8) for w in outcome.weights],
            "bias": round(outcome.bias, 8),
            "grad_norm": round(outcome.grad_norm, 8),
            "intake": {
                "accepted": outcome.intake_summary.accepted_count,
                "placeholders_masked": outcome.intake_summary.placeholder_count,
                "slices": outcome.intake_summary.slice_count,
            },
            "drift": outcome.drift_metrics.to_dict(),
            "top_recommendations": {
                qid: [r.fitting_sku for r in rows]
                for qid, rows in list(outcome.rankings.items())[:3]
            },
        }
    finally:
        ledger.close()


def run_bench(items: int, batches: int) -> dict[str, Any]:
    """Run streaming micro-batch throughput and tracemalloc bounded-memory benchmark."""
    replay = SpanReplayService()
    report = replay.run_streaming_memory_benchmark(total_items=items, num_batches=batches)
    return {"command": "bench", **report.to_dict()}


def run_fault_replay() -> dict[str, Any]:
    """Run 5-mode parity, placeholder/shift invariance, and rollback dirty-state fault replays."""
    replay = SpanReplayService()
    report = replay.run_full_fault_replay()
    return {"command": "fault-replay", **report}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="catenary-arm-select",
        description="High-speed railway catenary cantilever arm hardware selection CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run an end-to-end cantilever selection demo.")

    bench_p = sub.add_parser("bench", help="Run streaming micro-batch memory and speed benchmark.")
    bench_p.add_argument("--items", type=int, default=600, help="Total candidate items to stream.")
    bench_p.add_argument("--batches", type=int, default=30, help="Number of micro-batches.")

    sub.add_parser("fault-replay", help="Verify 5-mode parity, invariance, and rollback isolation.")

    serve_p = sub.add_parser("serve", help="Start the standard-library ThreadingHTTPServer API.")
    serve_p.add_argument(
        "--host",
        default=os.environ.get("CATENARY_HTTP_HOST", "127.0.0.1"),
        help="Bind host address.",
    )
    serve_p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("CATENARY_HTTP_PORT", "18491")),
        help="Bind TCP port.",
    )
    serve_p.add_argument(
        "--db",
        default=os.environ.get("CATENARY_LEDGER_DB", ":memory:"),
        help="SQLite ledger file path or ':memory:'.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        result = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["memory_bounded"] else 1

    if args.command == "fault-replay":
        result = run_fault_replay()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["all_passed"] else 1

    if args.command == "serve":
        server, api_app = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            api_app.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
