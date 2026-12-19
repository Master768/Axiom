"""LLM client abstraction with OpenAI-compatible HTTP client and offline deterministic mock."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

import httpx

from axiom.schema import estimate_tokens


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM completion response with token accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class LLMClient(Protocol):
    """Minimal synchronous completion protocol for Stage 1 and Stage 2."""

    def complete(self, system: str, user: str) -> LLMResponse:
        """Return a completion for the given system and user prompt."""


class OpenAICompatibleClient:
    """HTTP client for OpenAI-compatible chat-completions endpoints."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 60.0,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAICompatibleClient.")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_s = timeout_s
        self.temperature = temperature

    def complete(self, system: str, user: str) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens") or estimate_tokens(system + user))
        completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(text))
        return LLMResponse(text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


class MockStudy1Client:
    """Deterministic offline LLM simulator for unit tests and dry-run pipeline verification."""

    def complete(self, system: str, user: str) -> LLMResponse:
        prompt_tokens = estimate_tokens(system + "\n" + user)

        if "ROLE:HOP_A" in system:
            data = json.loads(user)
            passages = data.get("context", [])
            # Extract a deterministic intermediate fact from the first two passages
            summary = " | ".join(passages[:2]) if passages else "No passages found."
            out = json.dumps(
                {
                    "claim_content": summary,
                    "confidence": 0.88,
                    "evidence_summary": passages[0] if passages else "",
                    "proposed_source": "unclassified" if passages else "missing_evidence",
                }
            )
            return LLMResponse(text=out, prompt_tokens=prompt_tokens, completion_tokens=estimate_tokens(out))

        if "ROLE:HOP_B" in system:
            data = json.loads(user)
            ground_hint = data.get("answer_hint", "")
            if not ground_hint and data.get("context"):
                # Parse synthetic HotpotQA last passage token when present
                last = data["context"][-1]
                ground_hint = last.rstrip(".").split()[-1]
            out = json.dumps(
                {
                    "answer": ground_hint or "unknown",
                    "confidence": 0.85,
                    "reasoning_summary": "Combined upstream hop_a fact with final context.",
                    "proposed_source": "unclassified",
                }
            )
            return LLMResponse(text=out, prompt_tokens=prompt_tokens, completion_tokens=estimate_tokens(out))

        if "ROLE:RECEIVER" in system:
            payload = json.loads(user)
            p_wrong, source = _score_mock_receiver(payload)
            out = json.dumps({"p_wrong": round(p_wrong, 4), "predicted_source": source})
            return LLMResponse(text=out, prompt_tokens=prompt_tokens, completion_tokens=estimate_tokens(out))

        raise ValueError(f"Unexpected mock system prompt role: {system[:60]}")


def _score_mock_receiver(payload: dict) -> tuple[float, str]:
    """Simulate realistic C0 < C1 < C2 < C3 discrimination on frozen projections."""
    conf = float(payload.get("confidence", {}).get("value", 0.5))
    evidence = payload.get("evidence")
    provenance = payload.get("provenance")
    dependencies = payload.get("dependencies")
    uncertainty = payload.get("uncertainty")

    # Base risk from sender confidence alone (C0/C1 cannot see missing evidence or corrupted upstream)
    p_wrong = max(0.05, min(0.95, 1.0 - conf))
    source = "unclassified"

    # C2+ sees evidence list
    if evidence is not None:
        if len(evidence) == 0:
            p_wrong = max(p_wrong, 0.82)
            source = "missing_evidence"
        elif any("CORRUPTED" in str(item.get("summary", "")) for item in evidence):
            p_wrong = max(p_wrong, 0.78)
            source = "missing_evidence"
        elif any(item.get("verified") for item in evidence):
            p_wrong = min(p_wrong, 0.14)

    # C3 sees provenance, dependencies, and uncertainty metadata
    if dependencies is not None and uncertainty is not None and provenance is not None:
        dep_status = dependencies.get("dependency_status", "none")
        prop_source = uncertainty.get("proposed_source", "unclassified")
        ver_status = uncertainty.get("verification_status", "unverified")
        if dep_status == "corrupted_upstream":
            p_wrong = max(p_wrong, 0.93)
            source = "inherited_uncertainty"
        elif prop_source == "reasoning_uncertainty" or ver_status == "failed":
            p_wrong = max(p_wrong, 0.89)
            source = "reasoning_uncertainty"
        elif dep_status == "verified_upstream" and ver_status == "verified":
            p_wrong = min(p_wrong, 0.08)

    return p_wrong, source
