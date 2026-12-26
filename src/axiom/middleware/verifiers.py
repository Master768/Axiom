"""Plug-and-play verifier adapters: deterministic checks first + optional OpenAI-compatible callback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Protocol

import httpx

from axiom.schema import EpistemicMessage


@dataclass(frozen=True)
class VerifierResult:
    """Outcome of running a deterministic or LLM verifier on an EpistemicMessage."""

    verifier_name: str
    passed: bool
    post_verify_p_wrong: float
    verified_answer: str | None = None
    reason: str = ""
    tokens_used: int = 0
    is_deterministic: bool = False


class Verifier(Protocol):
    """Minimal protocol implemented by all AXIOM middleware verifiers."""

    name: str
    is_deterministic: bool

    def verify(self, msg: EpistemicMessage, context: str | None = None) -> VerifierResult:
        ...


class DeterministicValidator:
    """Wrap any fast local check (unit test, JSON schema, regex, SQL parser) as an AXIOM verifier."""

    def __init__(
        self,
        name: str,
        check_fn: Callable[[EpistemicMessage, str | None], tuple[bool, str]],
        pass_p_wrong: float = 0.02,
        fail_p_wrong: float = 0.98,
    ) -> None:
        self.name = name
        self.is_deterministic = True
        self._check_fn = check_fn
        self._pass_p = pass_p_wrong
        self._fail_p = fail_p_wrong

    def verify(self, msg: EpistemicMessage, context: str | None = None) -> VerifierResult:
        ok, reason = self._check_fn(msg, context)
        return VerifierResult(
            verifier_name=self.name,
            passed=ok,
            post_verify_p_wrong=self._pass_p if ok else self._fail_p,
            verified_answer=msg.claim.content if ok else None,
            reason=reason,
            tokens_used=0,
            is_deterministic=True,
        )


class OpenAICompatibleVerifier:
    """Optional blind verifier targeting any OpenAI-compatible endpoint (Groq, OpenAI, vLLM, LiteLLM)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        name: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout = timeout
        self.name = name or f"llm:{model}"
        self.is_deterministic = False

    def verify(self, msg: EpistemicMessage, context: str | None = None) -> VerifierResult:
        ctx_block = f"\nSource context:\n{context}" if context else ""
        prompt = (
            "Independently verify whether the following claim is factually supported. "
            'Return ONLY valid JSON: {"supported": true/false, "p_wrong": 0.0-1.0, '
            '"verified_answer": "<short answer>", "reason": "<brief>"}.\n'
            f"Claim: {msg.claim.content}{ctx_block}"
        )
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are a strict factual verifier. Output JSON only."},
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client() as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()

        raw = re.sub(r"<think>.*?</think>", "", data["choices"][0]["message"]["content"], flags=re.DOTALL).strip()
        parsed = json.loads(raw)
        p_wrong = max(0.0, min(1.0, float(parsed.get("p_wrong", 0.5))))
        usage = data.get("usage", {})
        tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
        return VerifierResult(
            verifier_name=self.name,
            passed=bool(parsed.get("supported", p_wrong <= 0.25)),
            post_verify_p_wrong=p_wrong,
            verified_answer=str(parsed.get("verified_answer", "")).strip() or None,
            reason=str(parsed.get("reason", "")),
            tokens_used=tokens,
            is_deterministic=False,
        )


class ValidatorChain:
    """Runs deterministic validators first; invokes optional LLM verifier only if still undecided."""

    def __init__(
        self,
        deterministic: list[DeterministicValidator] | None = None,
        llm_verifier: Verifier | None = None,
    ) -> None:
        self.deterministic = list(deterministic or [])
        self.llm_verifier = llm_verifier

    @property
    def has_deterministic(self) -> bool:
        return bool(self.deterministic)

    @property
    def has_any(self) -> bool:
        return bool(self.deterministic) or self.llm_verifier is not None

    def run(self, msg: EpistemicMessage, context: str | None = None) -> VerifierResult:
        last_det: VerifierResult | None = None
        for validator in self.deterministic:
            res = validator.verify(msg, context=context)
            last_det = res
            if not res.passed:
                # Fail fast on deterministic check — zero LLM tokens spent
                return res

        if self.llm_verifier is not None:
            return self.llm_verifier.verify(msg, context=context)

        if last_det is not None:
            return last_det

        return VerifierResult(
            verifier_name="none",
            passed=False,
            post_verify_p_wrong=1.0,
            reason="No verifier configured",
            is_deterministic=False,
        )
