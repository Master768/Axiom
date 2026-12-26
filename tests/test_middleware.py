"""Tests for AXIOM production middleware SDK (C3-lite, profiles, verifiers, AxiomGuard, audit)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from axiom.middleware import (
    AxiomGuard,
    DeterministicValidator,
    ValidatorChain,
    axiom_guard,
    from_c3_lite,
    load_profile,
    to_c3_lite,
)
from axiom.schema import (
    ClaimInfo,
    ConfidenceInfo,
    DependencyInfo,
    EpistemicMessage,
    EvidenceItem,
    ProvenanceInfo,
    UncertaintyInfo,
    estimate_tokens,
)


def _sample_msg(
    claim_id: str = "c1",
    content: str = "Paris",
    conf: float = 0.92,
    upstream: list[str] | None = None,
    source: str = "unclassified",
    with_evidence: bool = True,
) -> EpistemicMessage:
    ev = (
        [
            EvidenceItem(
                evidence_id="e1",
                type="passage",
                reference="doc_42",
                summary="Paris is the capital of France, located on the Seine River.",
                verified=True,
            )
        ]
        if with_evidence
        else []
    )
    return EpistemicMessage(
        claim=ClaimInfo(claim_id=claim_id, content=content),
        confidence=ConfidenceInfo(value=conf),
        evidence=ev,
        provenance=ProvenanceInfo(agent_id="agent_a", model_id="demo-model", method="qa"),
        dependencies=DependencyInfo(upstream_claim_ids=upstream or [], dependency_status="none"),
        uncertainty=UncertaintyInfo(proposed_source=source),  # type: ignore[arg-type]
    )


def test_c3_lite_roundtrip_and_token_reduction() -> None:
    msg = _sample_msg(upstream=["c0"], source="inherited_uncertainty")
    verbose_tok = estimate_tokens(msg.model_dump(exclude_none=True))
    wire = to_c3_lite(msg)
    lite_tok = wire.estimate_tokens()
    assert lite_tok < verbose_tok * 0.65, f"Expected >=35% reduction: {lite_tok} vs {verbose_tok}"

    restored = from_c3_lite(wire)
    assert restored.claim.claim_id == msg.claim.claim_id
    assert restored.claim.content == msg.claim.content
    assert restored.dependencies.upstream_claim_ids == ["c0"]
    assert restored.uncertainty.proposed_source == "inherited_uncertainty"


def test_deterministic_validator_fails_fast_and_propagates_upstream() -> None:
    det = DeterministicValidator(
        name="non_empty_json",
        check_fn=lambda m, _ctx: (m.claim.content != "BAD", "rejected BAD claim"),
    )
    guard = AxiomGuard(profile="balanced", verifiers=ValidatorChain(deterministic=[det]))

    # Step 1: risky claim triggers Verify -> deterministic validator rejects -> marks c1 failed
    res1 = guard.check(_sample_msg(claim_id="c1", content="BAD", conf=0.40, with_evidence=False))
    assert res1.initial_action == "Verify"
    assert res1.final_action == "Escalate"
    assert res1.accepted is False

    # Step 2: downstream claim citing c1 looks confident (0.98) but MUST catch corrupted_upstream
    res2 = guard.check(_sample_msg(claim_id="c2", content="Derived answer", conf=0.98, upstream=["c1"]))
    assert res2.upstream_corrupted is True
    assert res2.uncertainty_source == "inherited_uncertainty"
    assert res2.p_wrong_initial >= 0.55


def test_shift_circuit_breaker_halts_auto_accept() -> None:
    rng = np.random.default_rng(7)
    cal_scores = rng.beta(1.5, 10, size=60)  # clean low-risk calibration baseline
    guard = AxiomGuard(profile=load_profile("balanced"), calibration_scores=cal_scores)

    # Inject 12 high-risk incoming items to trigger KS+PSI drift alert
    last_res = None
    for i in range(12):
        last_res = guard.check(_sample_msg(claim_id=f"d{i}", conf=0.10, with_evidence=False))
    assert last_res is not None
    assert last_res.shift_report is not None
    assert last_res.shift_report.halt_certification is True

    # Now even a super-confident claim cannot be auto-accepted while drifted -> Escalate (no verifier)
    confident = guard.check(_sample_msg(claim_id="safe_looking", conf=0.99))
    assert confident.initial_action == "Escalate"
    assert confident.accepted is False


def test_decorator_and_jsonl_audit_log(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    guard = AxiomGuard(profile="balanced", audit_log_path=str(log_path))

    @axiom_guard(guard)
    def run_agent(city: str) -> EpistemicMessage:
        return _sample_msg(claim_id="dec_1", content=city, conf=0.95)

    res = run_agent("Chennai")
    assert res.accepted is True
    assert res.answer == "Chennai"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["claim_id"] == "dec_1"
    assert entry["final_action"] == "Accept"
    assert entry["wire_tokens_c3_lite"] < entry["verbose_tokens_c3"]
