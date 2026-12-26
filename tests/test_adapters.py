"""Tests for LangGraph node, MCP tool interceptor, and zero-dependency HTTP gateway adapters."""

from __future__ import annotations

import threading

import httpx

from axiom.middleware import AxiomGuard, create_http_server, guard_mcp_tool, guard_node
from axiom.schema import (
    ClaimInfo,
    ConfidenceInfo,
    DependencyInfo,
    EpistemicMessage,
    EvidenceItem,
    ProvenanceInfo,
)


def _msg(claim_id: str, content: str, conf: float = 0.94, upstream: list[str] | None = None) -> EpistemicMessage:
    return EpistemicMessage(
        claim=ClaimInfo(claim_id=claim_id, content=content),
        confidence=ConfidenceInfo(value=conf),
        evidence=[EvidenceItem(evidence_id="e1", type="doc", reference="d1", summary="Supported fact", verified=True)],
        provenance=ProvenanceInfo(agent_id="a1", model_id="demo", method="qa"),
        dependencies=DependencyInfo(upstream_claim_ids=upstream or [], dependency_status="none"),
    )


def test_langgraph_node_adapter() -> None:
    guard = AxiomGuard(profile="balanced")
    node = guard_node(guard)
    out = node({"epistemic_message": _msg("n1", "Chennai", conf=0.95).model_dump()})
    assert out["axiom_accepted"] is True
    assert out["answer"] == "Chennai"
    assert out["axiom_action"] == "Accept"
    assert isinstance(out["axiom_c3_lite"], str)


def test_mcp_tool_interceptor_adapter() -> None:
    guard = AxiomGuard(profile="balanced")

    @guard_mcp_tool(guard)
    def lookup_tool() -> EpistemicMessage:
        return _msg("m1", "Ambiguous", conf=0.20)

    resp = lookup_tool()
    assert resp["isError"] is True
    assert resp["structuredContent"]["final_action"] == "Escalate"
    assert resp["content"][0]["type"] == "text"


def test_http_gateway_endpoints() -> None:
    guard = AxiomGuard(profile="balanced")
    server = create_http_server(guard, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        root = httpx.get(f"{base}/", timeout=5)
        assert root.status_code == 200
        assert "endpoints" in root.json()

        h = httpx.get(f"{base}/health", timeout=5)
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        r1 = httpx.post(f"{base}/v1/guard/check", json={"message": _msg("h1", "Paris", 0.96).model_dump()}, timeout=5)
        assert r1.status_code == 200
        assert r1.json()["accepted"] is True

        mf = httpx.post(f"{base}/v1/guard/mark-failed", json={"claim_id": "u0"}, timeout=5)
        assert mf.status_code == 200

        r2 = httpx.post(
            f"{base}/v1/guard/check",
            json={"message": _msg("h2", "Derived", 0.99, upstream=["u0"]).model_dump()},
            timeout=5,
        )
        assert r2.status_code == 200
        assert r2.json()["upstream_corrupted"] is True
        assert r2.json()["accepted"] is False

        rst = httpx.post(f"{base}/v1/guard/reset", json={}, timeout=5)
        assert rst.status_code == 200
    finally:
        server.shutdown()
        server.server_close()
