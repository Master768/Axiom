"""Epistemic Message Contract and C0-C3 condition projection."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

UncertaintySource = Literal[
    "missing_evidence",
    "reasoning_uncertainty",
    "inherited_uncertainty",
    "requirement_ambiguity",
    "unclassified",
]

VerificationStatus = Literal[
    "unverified",
    "partially_verified",
    "verified",
    "failed",
]

Condition = Literal["C0", "C1", "C2", "C3"]


class ClaimInfo(BaseModel):
    """Core claim payload produced by an agent."""

    claim_id: str
    content: str
    type: str = "qa_answer"


class ConfidenceInfo(BaseModel):
    """Sender-reported confidence, treated as an unverified claim."""

    value: float = Field(ge=0.0, le=1.0)
    source: str = "sender_reported"
    calibration_status: str = "unverified"


class EvidenceItem(BaseModel):
    """Compact reference to supporting observations or tool outputs."""

    evidence_id: str
    type: str
    reference: str
    summary: str
    verified: bool = False


class ProvenanceInfo(BaseModel):
    """Origin and execution method of the claim."""

    agent_id: str
    model_id: str
    method: str
    tool_calls: list[str] = Field(default_factory=list)


class DependencyInfo(BaseModel):
    """Upstream claim references and inheritance status."""

    upstream_claim_ids: list[str] = Field(default_factory=list)
    dependency_status: str = "none"


class UncertaintyInfo(BaseModel):
    """Proposed uncertainty source and verification state."""

    proposed_source: UncertaintySource = "unclassified"
    receiver_assessment: UncertaintySource = "unclassified"
    verification_status: VerificationStatus = "unverified"


class EpistemicMessage(BaseModel):
    """Six-field AXIOM Epistemic Message Contract."""

    claim: ClaimInfo
    confidence: ConfidenceInfo
    evidence: list[EvidenceItem] = Field(default_factory=list)
    provenance: ProvenanceInfo
    dependencies: DependencyInfo = Field(default_factory=DependencyInfo)
    uncertainty: UncertaintyInfo = Field(default_factory=UncertaintyInfo)


def project_condition(msg: EpistemicMessage, condition: Condition) -> dict[str, Any]:
    """Deterministically project an EpistemicMessage into condition C0, C1, C2, or C3."""
    if condition == "C0":
        return {"claim": msg.claim.model_dump(exclude_none=True)}
    if condition == "C1":
        return {
            "claim": msg.claim.model_dump(exclude_none=True),
            "confidence": msg.confidence.model_dump(exclude_none=True),
        }
    if condition == "C2":
        return {
            "claim": msg.claim.model_dump(exclude_none=True),
            "confidence": msg.confidence.model_dump(exclude_none=True),
            "evidence": [e.model_dump(exclude_none=True) for e in msg.evidence],
        }
    if condition == "C3":
        return msg.model_dump(exclude_none=True)
    raise ValueError(f"Unsupported condition: {condition}")


def estimate_tokens(payload: dict[str, Any] | str) -> int:
    """Deterministic lightweight token estimate (~4 chars/token) for offline parity."""
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=True)
    return max(1, (len(text) + 3) // 4)
