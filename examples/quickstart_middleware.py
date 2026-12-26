"""Minimal quickstart for AXIOM production middleware (zero external API keys required)."""

from __future__ import annotations

from axiom.middleware import (
    AxiomGuard,
    DeterministicValidator,
    ValidatorChain,
    axiom_guard,
)
from axiom.schema import (
    ClaimInfo,
    ConfidenceInfo,
    DependencyInfo,
    EpistemicMessage,
    EvidenceItem,
    ProvenanceInfo,
    UncertaintyInfo,
)

# 1. Plug in fast deterministic checks first (optional OpenAICompatibleVerifier can follow)
validators = ValidatorChain(
    deterministic=[
        DeterministicValidator(
            name="non_empty_and_clean_deps",
            check_fn=lambda msg, _ctx: (
                len(msg.claim.content.strip()) > 0
                and msg.dependencies.dependency_status != "corrupted_upstream",
                "requires non-empty span and intact upstream dependencies",
            ),
        )
    ]
)

# 2. Configure middleware with a risk preset ('strict', 'balanced', 'cheap')
guard = AxiomGuard(profile="balanced", verifiers=validators, audit_log_path="results/demo_audit.jsonl")


# 3. Decorate any agent step that returns an EpistemicMessage
@axiom_guard(guard)
def agent_b_answer(claim_id: str, answer: str, conf: float, upstream_ids: list[str]) -> EpistemicMessage:
    return EpistemicMessage(
        claim=ClaimInfo(claim_id=claim_id, content=answer),
        confidence=ConfidenceInfo(value=conf),
        evidence=[EvidenceItem(evidence_id="e1", type="passage", reference="doc_1", summary="Retrieved fact", verified=True)],
        provenance=ProvenanceInfo(agent_id="agent_b", model_id="demo-model", method="multi_hop_qa"),
        dependencies=DependencyInfo(upstream_claim_ids=upstream_ids, dependency_status="inherited" if upstream_ids else "none"),
        uncertainty=UncertaintyInfo(proposed_source="unclassified"),
    )


if __name__ == "__main__":
    ok = agent_b_answer("c1", "Chennai", 0.94, [])
    print(f"[c1] action={ok.final_action} accepted={ok.accepted} c3_lite={ok.wire_tokens_c3_lite} tok vs verbose={ok.verbose_tokens_c3} tok ({ok.latency_ms:.3f} ms)")

    ambig = agent_b_answer("c2", "Needs clarification", 0.30, [])
    print(f"[c2] action={ambig.final_action} accepted={ambig.accepted} (marked failed in dependency registry)")

    downstream = agent_b_answer("c3", "Looks confident but cites failed c2", 0.98, ["c2"])
    print(f"[c3] action={downstream.final_action} upstream_corrupted={downstream.upstream_corrupted} source={downstream.uncertainty_source} p_wrong={downstream.p_wrong_initial}")
