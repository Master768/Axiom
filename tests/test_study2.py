"""Tests for AXIOM Study 2: 3-action delegation policy, Track A abstention, and cost model."""

from __future__ import annotations

from axiom.cost_model import CostWeights
from axiom.policy import DelegationInput, choose_initial_action
from axiom.study2_eval import TrajectoryOutcome, evaluate_policy_track_a
from experiments.run_study2 import _build_mock_study2_data


def test_source_aware_routing_verify_vs_escalate() -> None:
    w = CostWeights(w_verification=2.0, w_human=10.0, wrong_accept_loss=25.0)
    # Resolvable inherited uncertainty -> Verify (cheaper than Escalate)
    inherited = DelegationInput(
        trace_id="t1",
        sender_confidence=0.88,
        p_wrong_c1=0.10,
        p_wrong_c3=0.65,
        predicted_source_c3="inherited_uncertainty",
        envelope_tokens_c1=50,
        envelope_tokens_c3=270,
    )
    assert choose_initial_action(inherited, "axiom_full", w) == "Verify"

    # Requirement ambiguity -> automated Verify cannot fix it -> Escalate directly
    ambig = DelegationInput(
        trace_id="t2",
        sender_confidence=0.88,
        p_wrong_c1=0.10,
        p_wrong_c3=0.65,
        predicted_source_c3="requirement_ambiguity",
        envelope_tokens_c1=50,
        envelope_tokens_c3=270,
    )
    assert choose_initial_action(ambig, "axiom_full", w) == "Escalate"


def test_track_a_abstention_and_axiom_outperforms_baselines() -> None:
    inputs, outcomes = _build_mock_study2_data(50)
    w = CostWeights()

    m_fixed = evaluate_policy_track_a(inputs, outcomes, "fixed_confidence", w)
    m_cal = evaluate_policy_track_a(inputs, outcomes, "calibrated_confidence", w)
    m_nosrc = evaluate_policy_track_a(inputs, outcomes, "axiom_no_source", w)
    m_full = evaluate_policy_track_a(inputs, outcomes, "axiom_full", w)

    # Confidence-only accepts overconfident errors -> high selective risk
    assert m_fixed.selective_risk > 0.5
    assert m_cal.selective_risk > 0.5

    # AXIOM full clears errors via Verify and escalates ambiguity -> lowest selective risk & cost
    assert m_full.selective_risk == 0.0
    assert m_full.accept_coverage == 0.8
    assert m_full.escalate_rate == 0.2
    # Source-aware AXIOM achieves higher coverage and lower cost than axiom_no_source
    assert m_full.accept_coverage > m_nosrc.accept_coverage
    assert m_full.escalate_rate < m_nosrc.escalate_rate
    assert m_full.mean_operational_cost < m_nosrc.mean_operational_cost
