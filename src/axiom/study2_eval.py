"""Study 2 Track A evaluation: selective risk, coverage, escalation, verification, and cost."""

from __future__ import annotations

from dataclasses import dataclass

from axiom.cost_model import CostWeights, RawCost, operational_cost
from axiom.policy import (
    Action,
    DelegationInput,
    PolicyName,
    choose_initial_action,
    choose_post_verify_action,
)


@dataclass(frozen=True)
class TrajectoryOutcome:
    """Observed ground truth before and after independent verification for one trace."""

    trace_id: str
    initial_is_wrong: bool
    post_verify_is_wrong: bool
    post_verify_p_wrong: float
    verify_tokens: int = 180


@dataclass(frozen=True)
class PolicyMetrics:
    """Track A metrics for one delegation policy at a given threshold and cost setting."""

    policy: PolicyName
    n: int
    accept_coverage: float
    selective_risk: float
    joint_error: float
    end_to_end_correctness: float
    verify_rate: float
    escalate_rate: float
    post_verify_error: float
    mean_operational_cost: float
    mean_total_loss_plus_cost: float


def evaluate_policy_track_a(
    inputs: list[DelegationInput],
    outcomes: dict[str, TrajectoryOutcome],
    policy: PolicyName,
    weights: CostWeights,
    accept_threshold: float = 0.25,
    fixed_conf_threshold: float = 0.85,
) -> PolicyMetrics:
    """Simulate Track A (Escalate = abstention) over frozen inputs + verifier outcomes."""
    if not inputs:
        raise ValueError("inputs must be non-empty.")

    n = len(inputs)
    accepted_count = 0
    accepted_wrong = 0
    accepted_correct = 0
    verified_count = 0
    verified_wrong_after = 0
    escalated_count = 0
    op_costs: list[float] = []
    total_losses: list[float] = []

    uses_c3 = policy in ("axiom_no_source", "axiom_full")

    for item in inputs:
        out = outcomes[item.trace_id]
        env_tokens = item.envelope_tokens_c3 if uses_c3 else item.envelope_tokens_c1
        ver_calls = 0
        esc_calls = 0
        ver_tokens = 0

        action: Action = choose_initial_action(
            item=item,
            policy=policy,
            weights=weights,
            accept_threshold=accept_threshold,
            fixed_conf_threshold=fixed_conf_threshold,
        )

        if action == "Accept":
            accepted_count += 1
            is_wrong = out.initial_is_wrong
            if is_wrong:
                accepted_wrong += 1
            else:
                accepted_correct += 1
        elif action == "Verify":
            verified_count += 1
            ver_calls = 1
            ver_tokens = out.verify_tokens
            if out.post_verify_is_wrong:
                verified_wrong_after += 1
            final_action = choose_post_verify_action(out.post_verify_p_wrong, accept_threshold)
            if final_action == "Accept":
                accepted_count += 1
                is_wrong = out.post_verify_is_wrong
                if is_wrong:
                    accepted_wrong += 1
                else:
                    accepted_correct += 1
            else:
                escalated_count += 1
                esc_calls = 1
                is_wrong = False
        else:  # Escalate -> Track A abstention
            escalated_count += 1
            esc_calls = 1
            is_wrong = False

        raw = RawCost(
            inference_tokens=env_tokens + ver_tokens,
            verification_calls=ver_calls,
            human_escalations=esc_calls,
        )
        c_op = operational_cost(raw, weights)
        op_costs.append(c_op)
        total_losses.append(c_op + (weights.wrong_accept_loss if is_wrong else 0.0))

    selective_risk = (accepted_wrong / accepted_count) if accepted_count > 0 else 0.0
    post_verify_err = (verified_wrong_after / verified_count) if verified_count > 0 else 0.0

    return PolicyMetrics(
        policy=policy,
        n=n,
        accept_coverage=round(accepted_count / n, 4),
        selective_risk=round(selective_risk, 4),
        joint_error=round(accepted_wrong / n, 4),
        end_to_end_correctness=round(accepted_correct / n, 4),
        verify_rate=round(verified_count / n, 4),
        escalate_rate=round(escalated_count / n, 4),
        post_verify_error=round(post_verify_err, 4),
        mean_operational_cost=round(sum(op_costs) / n, 4),
        mean_total_loss_plus_cost=round(sum(total_losses) / n, 4),
    )
