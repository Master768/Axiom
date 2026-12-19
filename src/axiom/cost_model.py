"""Cost model for AXIOM Study 2: inference, verification, and human-intervention costs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostWeights:
    """Pre-specified cost weights and wrong-acceptance loss for delegation decisions."""

    w_inference: float = 0.001  # per token (normalized cost units)
    w_verification: float = 2.0  # per independent verification call
    w_human: float = 10.0  # per human escalation
    wrong_accept_loss: float = 25.0  # task loss when an incorrect claim is accepted


@dataclass(frozen=True)
class RawCost:
    """Raw operational quantities before weighting."""

    inference_tokens: int = 0
    verification_calls: int = 0
    human_escalations: int = 0


def operational_cost(raw: RawCost, weights: CostWeights) -> float:
    """Compute weighted operational cost C_total = w_i*C_inf + w_v*C_ver + w_h*C_hum."""
    return (
        weights.w_inference * raw.inference_tokens
        + weights.w_verification * raw.verification_calls
        + weights.w_human * raw.human_escalations
    )
