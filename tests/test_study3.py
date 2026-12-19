"""Unit tests for Study 3 trajectory-level selective risk control and Clopper-Pearson bounds."""

from __future__ import annotations

import numpy as np

from axiom.risk_control import (
    certify_frozen_threshold,
    clopper_pearson_upper,
    evaluate_on_test,
    min_accepted_for_zero_errors,
)


def test_clopper_pearson_exact_values() -> None:
    # With k=0 errors in n=41 accepted trajectories, 95% one-sided UCB = 1 - 0.05^(1/41) ~ 0.0704
    ucb = clopper_pearson_upper(0, 41, delta=0.05)
    assert abs(ucb - 0.0704) < 0.001
    assert clopper_pearson_upper(0, 0, delta=0.05) == 1.0
    assert clopper_pearson_upper(5, 5, delta=0.05) == 1.0

    # Zero-error sample-size requirements for alpha in {0.01, 0.05, 0.10}
    assert min_accepted_for_zero_errors(0.01, 0.05) == 299
    assert min_accepted_for_zero_errors(0.05, 0.05) == 59
    assert min_accepted_for_zero_errors(0.10, 0.05) == 29


def test_certification_abstains_when_underpowered() -> None:
    # Only 30 trajectories cannot certify alpha=0.05 even with 0 errors
    scores = np.linspace(0.01, 0.20, 30)
    wrong = np.zeros(30, dtype=int)
    cert = certify_frozen_threshold(scores, wrong, alpha=0.05, delta=0.05)
    assert cert.certified is False
    assert cert.selected_threshold is None

    ev = evaluate_on_test(scores, wrong, cert)
    assert ev.test_n_accepted == 0
    assert ev.within_alpha is None


def test_certification_succeeds_and_evaluates_test() -> None:
    # 80 safe items (score <= 0.2, 0 errors) + 20 risky items (score >= 0.6, all wrong)
    scores = np.concatenate([np.linspace(0.02, 0.20, 80), np.linspace(0.60, 0.95, 20)])
    wrong = np.concatenate([np.zeros(80, dtype=int), np.ones(20, dtype=int)])
    cert = certify_frozen_threshold(scores, wrong, alpha=0.05, delta=0.05)
    assert cert.certified is True
    assert cert.selected_threshold is not None
    assert cert.cal_ucb <= 0.05

    ev = evaluate_on_test(scores, wrong, cert)
    assert ev.test_observed_risk == 0.0
    assert ev.test_coverage == 0.8
    assert ev.within_alpha is True
