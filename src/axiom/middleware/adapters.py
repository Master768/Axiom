"""Zero-dependency production adapters: LangGraph node, MCP tool interceptor, and HTTP gateway."""

from __future__ import annotations

import argparse
import functools
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from axiom.middleware.guard import AxiomGuard, GuardResult
from axiom.schema import EpistemicMessage


def guard_result_to_dict(res: GuardResult) -> dict[str, Any]:
    """Serialize a GuardResult into a JSON-safe response dict."""
    return {
        "claim_id": res.claim_id,
        "initial_action": res.initial_action,
        "final_action": res.final_action,
        "accepted": res.accepted,
        "answer": res.answer,
        "p_wrong_initial": res.p_wrong_initial,
        "p_wrong_final": res.p_wrong_final,
        "uncertainty_source": res.uncertainty_source,
        "c3_lite": json.loads(res.wire_envelope.to_compact_json()),
        "wire_tokens_c3_lite": res.wire_tokens_c3_lite,
        "verbose_tokens_c3": res.verbose_tokens_c3,
        "latency_ms": res.latency_ms,
        "upstream_corrupted": res.upstream_corrupted,
        "shift_halted": bool(res.shift_report and res.shift_report.halt_certification),
        "verifier": (
            {
                "name": res.verifier_result.verifier_name,
                "passed": res.verifier_result.passed,
                "reason": res.verifier_result.reason,
                "tokens_used": res.verifier_result.tokens_used,
            }
            if res.verifier_result
            else None
        ),
    }


def guard_node(
    guard: AxiomGuard,
    message_key: str = "epistemic_message",
    context_key: str = "context",
    output_key: str = "answer",
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """LangGraph / state-dict workflow node wrapper (no hard dependency on langgraph)."""

    def node(state: dict[str, Any]) -> dict[str, Any]:
        raw_msg = state[message_key]
        msg = raw_msg if isinstance(raw_msg, EpistemicMessage) else EpistemicMessage.model_validate(raw_msg)
        ctx = str(state[context_key]) if context_key in state and state[context_key] is not None else None
        res = guard.check(msg, context=ctx)
        return {
            output_key: res.answer if res.accepted else None,
            "axiom_action": res.final_action,
            "axiom_accepted": res.accepted,
            "axiom_p_wrong": res.p_wrong_final,
            "axiom_source": res.uncertainty_source,
            "axiom_c3_lite": res.wire_envelope.to_compact_json(),
            "axiom_shift_halted": bool(res.shift_report and res.shift_report.halt_certification),
            "axiom_upstream_corrupted": res.upstream_corrupted,
        }

    return node


def guard_mcp_tool(
    guard: AxiomGuard,
    context_arg: str | None = None,
) -> Callable[[Callable[..., EpistemicMessage]], Callable[..., dict[str, Any]]]:
    """MCP tool-call interceptor returning a standard MCP content + structuredContent payload."""

    def decorator(fn: Callable[..., EpistemicMessage]) -> Callable[..., dict[str, Any]]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
            msg = fn(*args, **kwargs)
            if not isinstance(msg, EpistemicMessage):
                msg = EpistemicMessage.model_validate(msg)
            ctx = str(kwargs[context_arg]) if context_arg and context_arg in kwargs else None
            res = guard.check(msg, context=ctx)
            payload = guard_result_to_dict(res)
            text = res.answer if res.accepted else f"[AXIOM {res.final_action}] {res.uncertainty_source}"
            return {
                "content": [{"type": "text", "text": text}],
                "structuredContent": payload,
                "isError": not res.accepted,
            }

        return wrapper

    return decorator


def create_http_server(
    guard: AxiomGuard,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a zero-dependency threaded JSON HTTP gateway wrapping AxiomGuard.

    Endpoints:
      GET  /health               -> {"status": "ok", "profile": ...}
      POST /v1/guard/check       -> {"message": <EpistemicMessage>, "context": <optional str>}
      POST /v1/guard/mark-failed -> {"claim_id": "..."}
      POST /v1/guard/reset       -> clears failure registry and shift window
    """

    class AxiomHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep library logs quiet; structured audit goes to JsonlAuditLogger

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "service": "AXIOM Guard Middleware Gateway",
                        "version": "0.2.0",
                        "profile": guard.profile.name,
                        "alpha_target": guard.profile.alpha_target,
                        "endpoints": {
                            "GET /health": "Service status & active risk profile",
                            "POST /v1/guard/check": "Audit an EpistemicMessage and return Accept/Verify/Escalate",
                            "POST /v1/guard/mark-failed": "Mark an upstream claim_id as failed",
                            "POST /v1/guard/reset": "Reset failure registry and drift window",
                        },
                    },
                )
                return
            if self.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ok", "profile": guard.profile.name, "alpha_target": guard.profile.alpha_target},
                )
                return
            if self.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
                if self.path == "/v1/guard/check":
                    msg_raw = body.get("message", body)
                    msg = EpistemicMessage.model_validate(msg_raw)
                    ctx = str(body["context"]) if body.get("context") is not None else None
                    res = guard.check(msg, context=ctx)
                    self._send_json(HTTPStatus.OK, guard_result_to_dict(res))
                    return
                if self.path == "/v1/guard/mark-failed":
                    cid = str(body["claim_id"])
                    guard.mark_claim_failed(cid)
                    self._send_json(HTTPStatus.OK, {"status": "marked_failed", "claim_id": cid})
                    return
                if self.path == "/v1/guard/reset":
                    guard.clear_registry()
                    self._send_json(HTTPStatus.OK, {"status": "reset"})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), AxiomHandler)


def main_cli() -> None:
    """CLI entrypoint (`axiom-guard`) to start the AXIOM HTTP gateway."""
    parser = argparse.ArgumentParser(description="Run the AXIOM HTTP guard gateway.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--profile", default=None, help="strict | balanced | cheap (default: balanced)")
    parser.add_argument("--audit-log", default=None, help="Optional JSONL audit log path")
    args = parser.parse_args()

    guard = AxiomGuard(profile=args.profile, audit_log_path=args.audit_log)
    server = create_http_server(guard, host=args.host, port=args.port)
    print(f"AXIOM gateway listening on http://{args.host}:{args.port} (profile={guard.profile.name})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
