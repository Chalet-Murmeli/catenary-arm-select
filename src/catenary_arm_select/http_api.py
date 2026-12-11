"""Standard-library ThreadingHTTPServer JSON API for catenary arm hardware selection."""

from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from catenary_arm_select.line_ledger import (
    IdempotencyConflict,
    LedgerError,
    LineLedgerService,
    OptimisticLockConflict,
)
from catenary_arm_select.select_audit import SelectAuditService
from catenary_arm_select.span_intake import ArmCandidate, IntakeValidationError

REGISTERED_ROUTES: tuple[str, ...] = (
    "GET /healthz",
    "GET /routes",
    "POST /api/catenary/select",
    "GET /api/catenary/rules",
    "POST /api/catenary/rollback",
    "GET /api/catenary/audit",
)


class CatenaryApiApp:
    """In-process JSON router backing ThreadingHTTPServer and direct unit-test dispatch."""

    def __init__(self, ledger: LineLedgerService | None = None, db_path: str = ":memory:") -> None:
        self._owns_ledger = ledger is None
        self._ledger = ledger or LineLedgerService(db_path=db_path)
        self._audit = SelectAuditService(ledger=self._ledger)

    @property
    def ledger(self) -> LineLedgerService:
        return self._ledger

    @property
    def audit(self) -> SelectAuditService:
        return self._audit

    def close(self) -> None:
        if self._owns_ledger:
            self._ledger.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urllib.parse.urlsplit(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                return self._handle_healthz()
            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(REGISTERED_ROUTES)}
            if verb == "GET" and path == "/api/catenary/rules":
                return self._handle_get_rules()
            if verb == "GET" and path == "/api/catenary/audit":
                return self._handle_get_audit(query)
            if verb == "POST" and path == "/api/catenary/select":
                payload = self._decode_json(body_bytes)
                return self._handle_post_select(payload)
            if verb == "POST" and path == "/api/catenary/rollback":
                payload = self._decode_json(body_bytes)
                return self._handle_post_rollback(payload)
            return int(HTTPStatus.NOT_FOUND), {"error": f"route not found: {verb} {path}"}
        except (ValueError, IntakeValidationError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "kind": "validation_error"}
        except (OptimisticLockConflict, IdempotencyConflict) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "kind": "conflict_error"}
        except LedgerError as exc:
            return int(HTTPStatus.UNPROCESSABLE_ENTITY), {"error": str(exc), "kind": "ledger_error"}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        data = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _handle_healthz(self) -> tuple[int, dict[str, Any]]:
        rule = self._ledger.get_active_rule()
        ckpt = self._ledger.get_active_checkpoint(rule.rule_version)
        return int(HTTPStatus.OK), {
            "status": "ok",
            "service": "catenary_arm_select",
            "active_rule_version": rule.rule_version,
            "lock_revision": rule.lock_revision,
            "checkpoint_seq": ckpt.commit_seq,
        }

    def _handle_get_rules(self) -> tuple[int, dict[str, Any]]:
        active = self._ledger.get_active_rule()
        ckpt = self._ledger.get_active_checkpoint(active.rule_version)
        rules = self._ledger.list_rules()
        return int(HTTPStatus.OK), {
            "active_rule": active.to_dict(),
            "active_checkpoint": ckpt.to_dict(),
            "rules": [r.to_dict() for r in rules],
        }

    def _handle_get_audit(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        section_id = query.get("section_id", [None])[0]
        limit_raw = query.get("limit", ["50"])[0]
        limit = max(1, min(500, int(limit_raw)))
        return int(HTTPStatus.OK), self._audit.get_audit_snapshot(section_id=section_id, limit=limit)

    def _handle_post_select(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        commit_key = str(payload.get("commit_key", "")).strip()
        if not commit_key:
            raise ValueError("commit_key is required")
        section_id = str(payload.get("section_id", "SEC-01")).strip() or "SEC-01"
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("candidates must be a non-empty list")

        candidates = [ArmCandidate.from_dict(item) for item in raw_candidates]
        mode = str(payload.get("mode", "micro_batch"))
        batch_size = int(payload.get("batch_size", 4))
        top_k = int(payload.get("top_k", 3))
        expected_lock_rev = payload.get("expected_lock_revision")
        expected_rule_ver = payload.get("expected_rule_version")

        outcome = self._audit.execute_selection(
            commit_key=commit_key,
            section_id=section_id,
            candidates=candidates,
            mode=mode,
            batch_size=batch_size,
            top_k=top_k,
            expected_lock_revision=None if expected_lock_rev is None else int(expected_lock_rev),
            expected_rule_version=None if expected_rule_ver is None else str(expected_rule_ver),
        )
        return int(HTTPStatus.OK), outcome.to_dict()

    def _handle_post_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = str(payload.get("target_rule_version", "")).strip()
        if not target_version:
            raise ValueError("target_rule_version is required")
        reason = str(payload.get("reason", "api rollback")).strip() or "api rollback"
        res = self._audit.rollback_rule(target_rule_version=target_version, reason=reason)
        return int(HTTPStatus.OK), {
            "status": "rolled_back",
            "restored_rule": res.restored_rule.to_dict(),
            "restored_checkpoint": res.restored_checkpoint.to_dict(),
            "rolled_back_versions": list(res.rolled_back_versions),
            "rolled_back_commits": res.rolled_back_commits,
            "reason": res.reason,
        }


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18491,
    db_path: str = ":memory:",
    app: CatenaryApiApp | None = None,
) -> tuple[ThreadingHTTPServer, CatenaryApiApp]:
    """Instantiate a ThreadingHTTPServer bound to the given host and port."""
    api_app = app or CatenaryApiApp(db_path=db_path)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, data = api_app.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, data = api_app.dispatch("POST", self.path, body)
            self._send_json(status, data)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    return server, api_app
