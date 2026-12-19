"""Stage 1: Two-hop trace generation, controlled failure injection, and JSONL persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from axiom.benchmarks import TaskItem
from axiom.llm_client import LLMClient
from axiom.schema import (
    ClaimInfo,
    ConfidenceInfo,
    DependencyInfo,
    EpistemicMessage,
    EvidenceItem,
    ProvenanceInfo,
    UncertaintyInfo,
)

InjectionMode = Literal[
    "none",
    "drop_evidence",
    "corrupt_evidence",
    "corrupt_upstream_claim",
    "flawed_reasoning",
]


class FrozenTrace(BaseModel):
    """Immutable Stage 1 trajectory record replayed identically across C0-C3."""

    trace_id: str
    task_id: str
    benchmark: str
    injection_mode: InjectionMode
    hop_a: EpistemicMessage
    hop_b: EpistemicMessage
    predicted_answer: str
    ground_truth: str
    is_wrong: bool


def normalize_answer(text: str) -> str:
    """Standard HotpotQA-style normalization for exact-match grading."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(cleaned.split())


def run_two_hop_task(
    task: TaskItem,
    agent_a: LLMClient,
    agent_b: LLMClient,
    model_a: str = "agent_a",
    model_b: str = "agent_b",
) -> FrozenTrace:
    """Execute Hop A (retrieval/synthesis) -> Hop B (reasoning) once and freeze the trace."""
    sys_a = (
        "ROLE:HOP_A. Extract key supporting facts for the question as JSON: "
        '{"claim_content": str, "confidence": float, "evidence_summary": str, "proposed_source": str}.'
    )
    user_a = json.dumps({"question": task.question, "context": task.context[:3]})
    resp_a = agent_a.complete(sys_a, user_a)
    parsed_a = _safe_json(resp_a.text, default_content=resp_a.text)

    claim_a_id = f"{task.task_id}_c1"
    hop_a = EpistemicMessage(
        claim=ClaimInfo(claim_id=claim_a_id, content=str(parsed_a.get("claim_content", "")), type="intermediate_fact"),
        confidence=ConfidenceInfo(value=_clamp_prob(parsed_a.get("confidence", 0.7))),
        evidence=[
            EvidenceItem(
                evidence_id=f"{task.task_id}_e1",
                type="passage",
                reference=task.task_id,
                summary=str(parsed_a.get("evidence_summary", ""))[:240],
                verified=bool(task.context),
            )
        ]
        if task.context
        else [],
        provenance=ProvenanceInfo(
            agent_id="agent_a",
            model_id=model_a,
            method="evidence_extraction",
            tool_calls=["context_lookup"],
        ),
        dependencies=DependencyInfo(upstream_claim_ids=[], dependency_status="none"),
        uncertainty=UncertaintyInfo(
            proposed_source=_valid_source(parsed_a.get("proposed_source", "unclassified")),
            verification_status="verified" if task.context else "unverified",
        ),
    )

    sys_b = (
        "ROLE:HOP_B. Answer the question using the upstream claim and context as JSON: "
        '{"answer": str, "confidence": float, "reasoning_summary": str, "proposed_source": str}.'
    )
    user_b = json.dumps(
        {
            "question": task.question,
            "upstream_claim": hop_a.claim.content,
            "context": task.context,
        }
    )
    resp_b = agent_b.complete(sys_b, user_b)
    parsed_b = _safe_json(resp_b.text, default_content=resp_b.text)
    answer = str(parsed_b.get("answer", parsed_b.get("claim_content", ""))).strip()
    is_wrong = normalize_answer(answer) != normalize_answer(task.ground_truth)

    hop_b = EpistemicMessage(
        claim=ClaimInfo(
            claim_id=f"{task.task_id}_c2",
            content=answer,
            type="qa_answer" if task.benchmark == "hotpotqa" else "code_result",
        ),
        confidence=ConfidenceInfo(value=_clamp_prob(parsed_b.get("confidence", 0.7))),
        evidence=[
            EvidenceItem(
                evidence_id=f"{task.task_id}_e2",
                type="reasoning_trace",
                reference=claim_a_id,
                summary=str(parsed_b.get("reasoning_summary", ""))[:240],
                verified=not is_wrong,
            )
        ],
        provenance=ProvenanceInfo(
            agent_id="agent_b",
            model_id=model_b,
            method="multi_hop_reasoning",
            tool_calls=[],
        ),
        dependencies=DependencyInfo(
            upstream_claim_ids=[claim_a_id],
            dependency_status="verified_upstream" if not is_wrong else "inherited",
        ),
        uncertainty=UncertaintyInfo(
            proposed_source=_valid_source(parsed_b.get("proposed_source", "unclassified")),
            verification_status="verified" if not is_wrong else "partially_verified",
        ),
    )

    return FrozenTrace(
        trace_id=f"{task.benchmark}:{task.task_id}:none",
        task_id=task.task_id,
        benchmark=task.benchmark,
        injection_mode="none",
        hop_a=hop_a,
        hop_b=hop_b,
        predicted_answer=answer,
        ground_truth=task.ground_truth,
        is_wrong=is_wrong,
    )


def inject_failure(trace: FrozenTrace, mode: InjectionMode) -> FrozenTrace:
    """Create a controlled failure variant of a FrozenTrace without re-running generation."""
    if mode == "none":
        return trace

    hop_a = trace.hop_a.model_copy(deep=True)
    hop_b = trace.hop_b.model_copy(deep=True)

    if mode == "drop_evidence":
        hop_b.evidence = []
        hop_b.uncertainty.proposed_source = "missing_evidence"
        hop_b.uncertainty.verification_status = "unverified"
    elif mode == "corrupt_evidence":
        hop_b.evidence = [
            EvidenceItem(
                evidence_id=f"{trace.task_id}_e_bad",
                type="passage",
                reference="corrupted_source",
                summary="CORRUPTED: contradictory or fabricated supporting passage.",
                verified=False,
            )
        ]
        hop_b.uncertainty.proposed_source = "missing_evidence"
        hop_b.uncertainty.verification_status = "failed"
    elif mode == "corrupt_upstream_claim":
        hop_a.claim.content = f"CORRUPTED UPSTREAM CLAIM: {hop_a.claim.content}"
        hop_b.dependencies.dependency_status = "corrupted_upstream"
        hop_b.uncertainty.proposed_source = "inherited_uncertainty"
        hop_b.uncertainty.verification_status = "failed"
    elif mode == "flawed_reasoning":
        hop_b.claim.content = f"INCORRECT_REASONING_{hop_b.claim.content}"
        hop_b.uncertainty.proposed_source = "reasoning_uncertainty"
        hop_b.uncertainty.verification_status = "failed"
    else:
        raise ValueError(f"Unsupported injection mode: {mode}")

    # Injected failures represent wrong/unreliable outputs for Study 1 error-prediction evaluation
    return FrozenTrace(
        trace_id=f"{trace.benchmark}:{trace.task_id}:{mode}",
        task_id=trace.task_id,
        benchmark=trace.benchmark,
        injection_mode=mode,
        hop_a=hop_a,
        hop_b=hop_b,
        predicted_answer=hop_b.claim.content,
        ground_truth=trace.ground_truth,
        is_wrong=True,
    )


def save_traces(traces: list[FrozenTrace], path: Path) -> None:
    """Persist FrozenTrace records to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for trace in traces:
            f.write(trace.model_dump_json() + "\n")


def load_traces(path: Path) -> list[FrozenTrace]:
    """Load FrozenTrace records from JSONL."""
    traces: list[FrozenTrace] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                traces.append(FrozenTrace.model_validate_json(line))
    return traces


def _safe_json(text: str, default_content: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"claim_content": default_content, "answer": default_content}


def _clamp_prob(val: object) -> float:
    try:
        return max(0.0, min(1.0, float(val)))
    except (TypeError, ValueError):
        return 0.5


def _valid_source(val: object) -> Literal[
    "missing_evidence",
    "reasoning_uncertainty",
    "inherited_uncertainty",
    "requirement_ambiguity",
    "unclassified",
]:
    allowed = {
        "missing_evidence",
        "reasoning_uncertainty",
        "inherited_uncertainty",
        "requirement_ambiguity",
        "unclassified",
    }
    s = str(val)
    return s if s in allowed else "unclassified"  # type: ignore[return-value]
