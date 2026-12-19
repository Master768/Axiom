"""Study 2 Three-Action Delegation Policy (Accept, Verify, Escalate) and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from axiom.cost_model import CostWeights

Action = Literal["Accept", "Verify", "Escalate"]
PolicyName = Literal[
    "fixed_confidence",
    "calibrated_confidence",
    "verifier_first",
    "axiom_no_source",
    "axiom_full",
]


@dataclass(frozen=True)
class DelegationInput:
    """Per-item signals available to a delegation policy prior to Verify/Escalate."""

    trace_id: str
    sender_confidence: float
    p_wrong_c1: float
    p_wrong_c3: float
    predicted_source_c3: str
    envelope_tokens_c1: int
    envelope_tokens_c3: int
    has_deterministic_verifier: bool = False
    has_automated_verifier: bool = True


# Expected fraction of risk resolved by automated Verify, conditioned on uncertainty source.
_SOURCE_VERIFY_RESOLUTION: dict[str, float] = {
    "missing_evidence": 0.80,
    "inherited_uncertainty": 0.78,
    "reasoning_uncertainty": 0.70,
    "requirement_ambiguity": 0.05,  # Automated tools cannot resolve ambiguous user intent
    "unclassified": 0.45,
}


def choose_initial_action(
    item: DelegationInput,
    policy: PolicyName,
    weights: CostWeights,
    accept_threshold: float = 0.25,
    fixed_conf_threshold: float = 0.85,
) -> Action:
    """Select Accept, Verify, or Escalate for an incoming claim under `policy`."""
    if policy == "fixed_confidence":
        return "Accept" if item.sender_confidence >= fixed_conf_threshold else "Escalate"

    if policy == "calibrated_confidence":
        return "Accept" if item.p_wrong_c1 <= accept_threshold else "Escalate"

    if policy == "verifier_first":
        if item.has_deterministic_verifier and item.has_automated_verifier:
            return "Verify"
        if item.p_wrong_c1 <= accept_threshold:
            return "Accept"
        return "Verify" if item.has_automated_verifier else "Escalate"

    if policy == "axiom_no_source":
        return _min_expected_cost_action(
            p_wrong=item.p_wrong_c3,
            resolve_frac=0.55 if item.has_automated_verifier else 0.0,
            has_verifier=item.has_automated_verifier,
            weights=weights,
            accept_threshold=accept_threshold,
        )

    if policy == "axiom_full":
        resolve_frac = (
            _SOURCE_VERIFY_RESOLUTION.get(item.predicted_source_c3, 0.45)
            if item.has_automated_verifier
            else 0.0
        )
        return _min_expected_cost_action(
            p_wrong=item.p_wrong_c3,
            resolve_frac=resolve_frac,
            has_verifier=item.has_automated_verifier,
            weights=weights,
            accept_threshold=accept_threshold,
        )

    raise ValueError(f"Unsupported policy: {policy}")


def choose_post_verify_action(
    post_verify_p_wrong: float,
    accept_threshold: float = 0.25,
) -> Literal["Accept", "Escalate"]:
    """Decide whether to Accept or Escalate after independent verification runs."""
    return "Accept" if post_verify_p_wrong <= accept_threshold else "Escalate"


def _min_expected_cost_action(
    p_wrong: float,
    resolve_frac: float,
    has_verifier: bool,
    weights: CostWeights,
    accept_threshold: float,
) -> Action:
    """Evaluate argmin_{a in {A, V, E}} [E(L | x, a) + C(a)] with risk cap guard."""
    loss_accept = p_wrong * weights.wrong_accept_loss
    if p_wrong <= accept_threshold and loss_accept <= weights.w_verification:
        return "Accept"

    # Expected residual risk after Verify; if still too high, Verify also incurs Escalate cost
    residual_p = p_wrong * (1.0 - resolve_frac)
    if residual_p <= accept_threshold:
        cost_verify = weights.w_verification + residual_p * weights.wrong_accept_loss
    else:
        # Verification fails to clear threshold -> falls through to Escalate
        cost_verify = weights.w_verification + weights.w_human

    cost_escalate = weights.w_human

    if p_wrong <= accept_threshold and loss_accept <= min(cost_verify, cost_escalate):
        return "Accept"
    if has_verifier and resolve_frac > 0.15 and cost_verify < cost_escalate:
        return "Verify"
    return "Escalate"
