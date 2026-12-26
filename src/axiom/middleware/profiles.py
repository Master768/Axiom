"""Config-driven cost and risk profiles for AXIOM production middleware."""

from __future__ import annotations

import os
from dataclasses import dataclass

from axiom.cost_model import CostWeights
from axiom.policy import PolicyName


@dataclass(frozen=True)
class RiskProfile:
    """Deployment risk/cost configuration preset."""

    name: str
    policy: PolicyName
    weights: CostWeights
    accept_threshold: float
    alpha_target: float
    shift_ks_alpha: float = 0.01
    shift_psi_threshold: float = 0.25
    halt_on_shift: bool = True
    shift_window_size: int = 50


RISK_PROFILES: dict[str, RiskProfile] = {
    "strict": RiskProfile(
        name="strict",
        policy="axiom_full",
        weights=CostWeights(w_inference=0.001, w_verification=1.0, w_human=8.0, wrong_accept_loss=40.0),
        accept_threshold=0.10,
        alpha_target=0.05,
        shift_ks_alpha=0.02,
        shift_psi_threshold=0.20,
        halt_on_shift=True,
    ),
    "balanced": RiskProfile(
        name="balanced",
        policy="axiom_full",
        weights=CostWeights(w_inference=0.001, w_verification=2.0, w_human=10.0, wrong_accept_loss=25.0),
        accept_threshold=0.25,
        alpha_target=0.15,
        shift_ks_alpha=0.01,
        shift_psi_threshold=0.25,
        halt_on_shift=True,
    ),
    "cheap": RiskProfile(
        name="cheap",
        policy="axiom_full",
        weights=CostWeights(w_inference=0.001, w_verification=4.0, w_human=20.0, wrong_accept_loss=15.0),
        accept_threshold=0.35,
        alpha_target=0.25,
        shift_ks_alpha=0.005,
        shift_psi_threshold=0.35,
        halt_on_shift=True,
    ),
}


def load_profile(name: str | None = None) -> RiskProfile:
    """Load a RiskProfile by name or AXIOM_PROFILE env var (default: 'balanced')."""
    key = (name or os.environ.get("AXIOM_PROFILE", "balanced")).strip().lower()
    if key not in RISK_PROFILES:
        valid = ", ".join(sorted(RISK_PROFILES))
        raise ValueError(f"Unknown AXIOM profile '{key}'. Valid profiles: {valid}")
    return RISK_PROFILES[key]
