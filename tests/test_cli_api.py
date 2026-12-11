"""Unit tests for CLI commands and ThreadingHTTPServer JSON API."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from catenary_arm_select.cli import main as cli_main
from catenary_arm_select.http_api import CatenaryApiApp, create_http_server
from catenary_arm_select.span_intake import SpanIntakeService


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.app = CatenaryApiApp(db_path=":memory:")
        self.intake = SpanIntakeService()
        self.sample_candidates = [
            c.to_dict()
            for c in self.intake.build_corridor_dataset(num_queries=3, skus_per_query=3, seed=81)
        ]

    def tearDown(self) -> None:
        self.app.close()

    def test_direct_healthz_and_routes_dispatch(self) -> None:
        status_h, health = self.app.dispatch("GET", "/healthz")
        status_r, routes = self.app.dispatch("GET", "/routes")
        self.assertEqual(status_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_rule_version"], "rule-v1")
        self.assertEqual(status_r, 200)
        self.assertIn("POST /api/catenary/select", routes["routes"])

    def test_select_rules_and_audit_lifecycle_via_dispatch(self) -> None:
        body = json.dumps(
            {
                "commit_key": "api-sec01-01",
                "section_id": "SEC-01",
                "mode": "micro_batch",
                "batch_size": 3,
                "top_k": 2,
                "candidates": self.sample_candidates,
            }
        ).encode("utf-8")
        status, res = self.app.dispatch("POST", "/api/catenary/select", body)
        self.assertEqual(status, 200)
        self.assertEqual(res["audit_status"], "COMMITTED")
        self.assertEqual(len(res["rankings"]), 3)

        status_rules, rules_data = self.app.dispatch("GET", "/api/catenary/rules")
        self.assertEqual(status_rules, 200)
        self.assertEqual(rules_data["active_checkpoint"]["commit_seq"], 1)

        status_audit, audit_data = self.app.dispatch("GET", "/api/catenary/audit?section_id=SEC-01&limit=10")
        self.assertEqual(status_audit, 200)
        self.assertEqual(audit_data["summary"]["committed_active"], 1)

    def test_rollback_endpoint_restores_previous_rule(self) -> None:
        self.app.ledger.register_rule_version(rule_version="rule-v2", line_corridor="TEST-V2")
        rb_body = json.dumps({"target_rule_version": "rule-v1", "reason": "api test rollback"}).encode("utf-8")
        status, data = self.app.dispatch("POST", "/api/catenary/rollback", rb_body)
        self.assertEqual(status, 200)
        self.assertEqual(data["restored_rule"]["rule_version"], "rule-v1")
        self.assertIn("rule-v2", data["rolled_back_versions"])

    def test_validation_and_conflict_error_status_codes(self) -> None:
        bad_status, _ = self.app.dispatch("POST", "/api/catenary/select", b'{"candidates": []}')
        self.assertEqual(bad_status, 400)

        stale_body = json.dumps(
            {
                "commit_key": "api-stale-lock",
                "section_id": "SEC-01",
                "expected_lock_revision": 999,
                "candidates": self.sample_candidates,
            }
        ).encode("utf-8")
        conflict_status, conflict_data = self.app.dispatch("POST", "/api/catenary/select", stale_body)
        self.assertEqual(conflict_status, 409)
        self.assertEqual(conflict_data["kind"], "conflict_error")

    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        for argv in (["demo"], ["bench", "--items", "120", "--batches", "6"], ["fault-replay"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["command"], argv[0])

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, srv_app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            srv_app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
