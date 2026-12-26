"""AxiomGuard: framework-agnostic production middleware and @axiom_guard decorator."""

from __future__ import annotations

import functools
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from axiom.middleware.audit import JsonlAuditLogger
from axiom.middleware.profiles import RiskProfile, load_profile
from axiom.middleware.verifiers import ValidatorChain, VerifierResult
from axiom.middleware.wire import C3LiteEnvelope, to_c3_lite
from axiom.policy import Action, DelegationInput, choose_initial_action, choose_post_verify_action
from axiom.schema import EpistemicMessage, UncertaintySource, estimate_tokens
from axiom.shift_detector import ShiftReport, check_distribution_shift


@dataclass(frozen=True)
class GuardResult:
    """Structured output returned by AxiomGuard.check() for every agent handoff."""

    claim_id: str
    initial_action: Action
    final_action: Action
    accepted: bool
    answer: str
    p_wrong_initial: float
    p_wrong_final: float
    uncertainty_source: UncertaintySource
    wire_envelope: C3LiteEnvelope
    wire_tokens_c3_lite: int
    verbose_tokens_c3: int
    latency_ms: float
    verifier_result: VerifierResult | None = None
    shift_report: ShiftReport | None = None
    upstream_corrupted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _estimate_risk_heuristic(msg: EpistemicMessage, upstream_corrupted: bool) -> tuple[float, UncertaintySource]:
    """Fast default risk/source estimator when no external risk model callback is supplied."""
    base_p = 1.0 - float(msg.confidence.value)
    src: UncertaintySource = msg.uncertainty.proposed_source

    if upstream_corrupted or msg.dependencies.dependency_status not in ("none", "inherited"):
        return max(base_p, 0.55), "inherited_uncertainty"

    if src == "requirement_ambiguity":
        return max(base_p, 0.60), "requirement_ambiguity"

    if not msg.evidence and msg.uncertainty.verification_status == "unverified":
        return max(base_p, 0.35), (src if src != "unclassified" else "missing_evidence")

    return max(0.0, min(1.0, base_p)), src


class AxiomGuard:
    """Drop-in provenance-aware delegation middleware for multi-agent Python workflows."""

    def __init__(
        self,
        profile: RiskProfile | str | None = None,
        verifiers: ValidatorChain | None = None,
        calibration_scores: list[float] | np.ndarray | None = None,
        risk_estimator: Callable[[EpistemicMessage, bool], tuple[float, UncertaintySource]] | None = None,
        audit_log_path: str | None = None,
    ) -> None:
        self.profile = profile if isinstance(profile, RiskProfile) else load_profile(profile)
        self.verifiers = verifiers or ValidatorChain()
        self._risk_estimator = risk_estimator or _estimate_risk_heuristic
        self._cal_scores = (
            np.asarray(calibration_scores, dtype=float) if calibration_scores is not None else None
        )
        self._recent_scores: deque[float] = deque(maxlen=self.profile.shift_window_size)
        self._failed_claims: set[str] = set()
        self._audit = JsonlAuditLogger(audit_log_path) if audit_log_path else None

    def mark_claim_failed(self, claim_id: str) -> None:
        """Record an upstream failure so downstream dependents automatically flag inherited_uncertainty."""
        self._failed_claims.add(claim_id)

    def clear_registry(self) -> None:
        """Reset tracked upstream failures and rolling shift window."""
        self._failed_claims.clear()
        self._recent_scores.clear()

    def check(self, msg: EpistemicMessage, context: str | None = None) -> GuardResult:
        """Audit an incoming EpistemicMessage and execute Accept / Verify / Escalate."""
        t0 = time.perf_counter()

        # 1. Dependency propagation check
        upstream_corrupted = any(cid in self._failed_claims for cid in msg.dependencies.upstream_claim_ids)
        if upstream_corrupted:
            msg = msg.model_copy(deep=True)
            msg.dependencies.dependency_status = "corrupted_upstream"
            msg.uncertainty.proposed_source = "inherited_uncertainty"

        # 2. Compact C3-lite wire encoding
        wire = to_c3_lite(msg)
        wire_tokens = wire.estimate_tokens()
        verbose_tokens = estimate_tokens(msg.model_dump(exclude_none=True))

        # 3. Estimate risk + uncertainty source
        p_wrong, src = self._risk_estimator(msg, upstream_corrupted)
        self._recent_scores.append(p_wrong)

        # 4. Runtime KS + PSI distribution-shift circuit breaker
        shift_rep: ShiftReport | None = None
        if self._cal_scores is not None and len(self._recent_scores) >= 10:
            shift_rep = check_distribution_shift(
                self._cal_scores,
                np.asarray(self._recent_scores, dtype=float),
                alpha_ks=self.profile.shift_ks_alpha,
                psi_threshold=self.profile.shift_psi_threshold,
            )

        # 5. Three-action delegation policy (Proposition 1)
        d_inp = DelegationInput(
            trace_id=msg.claim.claim_id,
            sender_confidence=msg.confidence.value,
            p_wrong_c1=1.0 - msg.confidence.value,
            p_wrong_c3=p_wrong,
            predicted_source_c3=src,
            envelope_tokens_c1=max(1, wire_tokens // 2),
            envelope_tokens_c3=wire_tokens,
            has_deterministic_verifier=self.verifiers.has_deterministic,
            has_automated_verifier=self.verifiers.has_any,
        )
        initial_action = choose_initial_action(
            item=d_inp,
            policy=self.profile.policy,
            weights=self.profile.weights,
            accept_threshold=self.profile.accept_threshold,
        )

        # Halt auto-Accept when drift is detected and halt_on_shift is enabled
        if (
            self.profile.halt_on_shift
            and shift_rep is not None
            and shift_rep.halt_certification
            and initial_action == "Accept"
        ):
            initial_action = "Verify" if self.verifiers.has_any else "Escalate"

        # 6. Execute action
        ver_res: VerifierResult | None = None
        final_action: Action = initial_action
        p_final = p_wrong
        answer = msg.claim.content

        if initial_action == "Verify":
            ver_res = self.verifiers.run(msg, context=context)
            p_final = ver_res.post_verify_p_wrong
            final_action = choose_post_verify_action(p_final, accept_threshold=self.profile.accept_threshold)
            if ver_res.verified_answer and final_action == "Accept":
                answer = ver_res.verified_answer

        accepted = final_action == "Accept"
        if not accepted:
            self._failed_claims.add(msg.claim.claim_id)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = GuardResult(
            claim_id=msg.claim.claim_id,
            initial_action=initial_action,
            final_action=final_action,
            accepted=accepted,
            answer=answer,
            p_wrong_initial=round(p_wrong, 4),
            p_wrong_final=round(p_final, 4),
            uncertainty_source=src,
            wire_envelope=wire,
            wire_tokens_c3_lite=wire_tokens,
            verbose_tokens_c3=verbose_tokens,
            latency_ms=round(latency_ms, 3),
            verifier_result=ver_res,
            shift_report=shift_rep,
            upstream_corrupted=upstream_corrupted,
        )

        if self._audit is not None:
            self._audit.log(
                {
                    "claim_id": result.claim_id,
                    "profile": self.profile.name,
                    "initial_action": result.initial_action,
                    "final_action": result.final_action,
                    "accepted": result.accepted,
                    "p_wrong_initial": result.p_wrong_initial,
                    "p_wrong_final": result.p_wrong_final,
                    "uncertainty_source": result.uncertainty_source,
                    "wire_tokens_c3_lite": result.wire_tokens_c3_lite,
                    "verbose_tokens_c3": result.verbose_tokens_c3,
                    "latency_ms": result.latency_ms,
                    "verifier": ver_res.verifier_name if ver_res else None,
                    "verifier_tokens": ver_res.tokens_used if ver_res else 0,
                    "shift_halted": bool(shift_rep and shift_rep.halt_certification),
                    "upstream_corrupted": result.upstream_corrupted,
                }
            )
        return result


def axiom_guard(
    guard: AxiomGuard,
    context_arg: str | None = None,
) -> Callable[[Callable[..., EpistemicMessage]], Callable[..., GuardResult]]:
    """Decorator wrapping any agent step returning an EpistemicMessage with AxiomGuard.check()."""

    def decorator(fn: Callable[..., EpistemicMessage]) -> Callable[..., GuardResult]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> GuardResult:
            msg = fn(*args, **kwargs)
            if not isinstance(msg, EpistemicMessage):
                raise TypeError(
                    f"@axiom_guard expected EpistemicMessage from {fn.__name__}, got {type(msg).__name__}"
                )
            ctx = str(kwargs[context_arg]) if context_arg and context_arg in kwargs else None
            if not msg.claim.claim_id:
                msg = msg.model_copy(deep=True)
                msg.claim.claim_id = str(uuid.uuid4())
            return guard.check(msg, context=ctx)

        return wrapper

    return decorator
