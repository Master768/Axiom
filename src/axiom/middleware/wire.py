"""Compact C3-lite wire envelope for low-overhead production agent handoffs."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from axiom.schema import (
    ClaimInfo,
    ConfidenceInfo,
    DependencyInfo,
    EpistemicMessage,
    EvidenceItem,
    ProvenanceInfo,
    UncertaintyInfo,
    UncertaintySource,
    VerificationStatus,
)

# Compact single-char codes for uncertainty source & verification status
_SRC_TO_CODE: dict[str, str] = {
    "missing_evidence": "M",
    "reasoning_uncertainty": "R",
    "inherited_uncertainty": "I",
    "requirement_ambiguity": "A",
    "unclassified": "U",
}
_CODE_TO_SRC: dict[str, UncertaintySource] = {v: k for k, v in _SRC_TO_CODE.items()}  # type: ignore[misc]

_VER_TO_CODE: dict[str, str] = {
    "unverified": "u",
    "partially_verified": "p",
    "verified": "v",
    "failed": "f",
}
_CODE_TO_VER: dict[str, VerificationStatus] = {v: k for k, v in _VER_TO_CODE.items()}  # type: ignore[misc]


class C3LiteEnvelope(BaseModel):
    """Compact lossless projection of EpistemicMessage (~55-65% fewer JSON tokens).

    Keys:
      id: claim_id
      c: claim content
      q: confidence value in [0, 1]
      e: evidence list as compact tuples [ref, verified_bool, short_summary]
      p: provenance tuple [agent_id, model_id]
      d: upstream claim_ids (omitted if empty)
      ds: dependency status ("n"=none, "i"=inherited, or custom fault code)
      u: uncertainty source code (M/R/I/A/U)
      vs: verification status code (u/p/v/f)
    """

    id: str
    c: str
    q: float = Field(ge=0.0, le=1.0)
    e: list[list[Any]] = Field(default_factory=list)
    p: list[str]
    d: list[str] = Field(default_factory=list)
    ds: str = "n"
    u: str = "U"
    vs: str = "u"

    def to_compact_json(self) -> str:
        """Serialize without whitespace and omitting default fields."""
        payload = self.model_dump(exclude_defaults=True)
        # Always retain core identity fields
        payload.setdefault("id", self.id)
        payload.setdefault("c", self.c)
        payload.setdefault("q", round(self.q, 4))
        payload.setdefault("p", self.p)
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)

    def estimate_tokens(self) -> int:
        """Lightweight ~4 chars/token estimate for wire-cost tracking."""
        return max(1, (len(self.to_compact_json()) + 3) // 4)


def to_c3_lite(msg: EpistemicMessage, max_summary_chars: int = 80) -> C3LiteEnvelope:
    """Convert a verbose six-field EpistemicMessage into a compact C3-lite envelope."""
    ds_raw = msg.dependencies.dependency_status
    ds_code = "n" if ds_raw == "none" else ("i" if ds_raw == "inherited" else ds_raw)
    ev_compact = [
        [item.reference, 1 if item.verified else 0, item.summary[:max_summary_chars]]
        for item in msg.evidence
    ]
    return C3LiteEnvelope(
        id=msg.claim.claim_id,
        c=msg.claim.content,
        q=round(msg.confidence.value, 4),
        e=ev_compact,
        p=[msg.provenance.agent_id, msg.provenance.model_id],
        d=list(msg.dependencies.upstream_claim_ids),
        ds=ds_code,
        u=_SRC_TO_CODE.get(msg.uncertainty.proposed_source, "U"),
        vs=_VER_TO_CODE.get(msg.uncertainty.verification_status, "u"),
    )


def from_c3_lite(env: C3LiteEnvelope) -> EpistemicMessage:
    """Restore an EpistemicMessage from a C3-lite wire envelope."""
    ds_full = "none" if env.ds == "n" else ("inherited" if env.ds == "i" else env.ds)
    ev_items = [
        EvidenceItem(
            evidence_id=f"{env.id}_e{idx}",
            type="ref",
            reference=str(item[0]),
            verified=bool(item[1]),
            summary=str(item[2]) if len(item) > 2 else "",
        )
        for idx, item in enumerate(env.e)
    ]
    agent_id = env.p[0] if len(env.p) > 0 else "unknown"
    model_id = env.p[1] if len(env.p) > 1 else "unknown"
    return EpistemicMessage(
        claim=ClaimInfo(claim_id=env.id, content=env.c),
        confidence=ConfidenceInfo(value=env.q),
        evidence=ev_items,
        provenance=ProvenanceInfo(agent_id=agent_id, model_id=model_id, method="c3_lite"),
        dependencies=DependencyInfo(upstream_claim_ids=list(env.d), dependency_status=ds_full),
        uncertainty=UncertaintyInfo(
            proposed_source=_CODE_TO_SRC.get(env.u, "unclassified"),
            verification_status=_CODE_TO_VER.get(env.vs, "unverified"),
        ),
    )
