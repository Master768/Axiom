"""Trajectory-level selective risk control and exact finite-sample certification (Study 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class CertificationResult:
    """Result of frozen-policy fixed-sequence Clopper-Pearson certification."""

    alpha: float
    delta: float
    certified: bool
    selected_threshold: float | None
    cal_n_total: int
    cal_n_accepted: int
    cal_n_errors: int
    cal_observed_risk: float
    cal_ucb: float
    cal_coverage: float


@dataclass(frozen=True)
class TestEvaluation:
    """Held-out test evaluation of a certified (or uncertified) acceptance threshold."""

    threshold: float | None
    test_n_total: int
    test_n_accepted: int
    test_n_errors: int
    test_observed_risk: float
    test_coverage: float
    test_joint_error: float
    within_alpha: bool | None


def clopper_pearson_upper(k: int, n: int, delta: float = 0.05) -> float:
    """Exact one-sided (1 - delta) upper confidence bound for Binomial(n, p) given k errors."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def min_accepted_for_zero_errors(alpha: float, delta: float = 0.05) -> int:
    """Minimum accepted calibration trajectories needed (assuming k=0 errors) to certify alpha."""
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1).")
    return int(np.ceil(np.log(delta) / np.log(1.0 - alpha)))


def certify_frozen_threshold(
    cal_risk_scores: np.ndarray,
    cal_is_wrong: np.ndarray,
    alpha: float,
    candidate_thresholds: list[float] | None = None,
    delta: float = 0.05,
    min_accepted: int = 10,
) -> CertificationResult:
    """Select and certify the loosest threshold using fixed-sequence testing (strict -> loose).

    A trajectory is accepted iff its risk score <= threshold. Walking from strictest to
    loosest and stopping at the first UCB > alpha preserves family-wise validity at level delta
    under independent/exchangeable calibration trajectories.
    """
    scores = np.asarray(cal_risk_scores, dtype=float)
    wrong = np.asarray(cal_is_wrong, dtype=int)
    n_total = len(scores)
    if n_total == 0:
        raise ValueError("Calibration set must be non-empty.")

    grid = sorted(candidate_thresholds) if candidate_thresholds is not None else sorted(
        {round(float(x), 4) for x in np.linspace(0.0, 1.0, 21)}
    )
    # Thresholds with n_acc < min_n_zero cannot reject H0: risk > alpha even at k=0 errors
    # (empty rejection region), so skipping them preserves exact FWER <= delta.
    effective_min = max(min_accepted, min_accepted_for_zero_errors(alpha, delta))

    last_valid: CertificationResult | None = None
    for thr in grid:
        mask = scores <= thr
        n_acc = int(np.sum(mask))
        if n_acc < effective_min:
            continue
        k_err = int(np.sum(wrong[mask]))
        ucb = clopper_pearson_upper(k_err, n_acc, delta=delta)
        obs_risk = k_err / n_acc
        cov = n_acc / n_total
        if ucb <= alpha:
            last_valid = CertificationResult(
                alpha=alpha,
                delta=delta,
                certified=True,
                selected_threshold=float(thr),
                cal_n_total=n_total,
                cal_n_accepted=n_acc,
                cal_n_errors=k_err,
                cal_observed_risk=round(obs_risk, 4),
                cal_ucb=round(ucb, 4),
                cal_coverage=round(cov, 4),
            )
        else:
            # Fixed-sequence stopping: halt at first failure to preserve FWER <= delta
            break

    if last_valid is not None:
        return last_valid

    # Abstain: no candidate threshold met the statistical upper bound <= alpha
    best_ucb = 1.0
    best_n = 0
    best_k = 0
    best_cov = 0.0
    best_obs = 0.0
    for thr in grid:
        mask = scores <= thr
        n_acc = int(np.sum(mask))
        if n_acc >= min_accepted:
            k_err = int(np.sum(wrong[mask]))
            ucb = clopper_pearson_upper(k_err, n_acc, delta=delta)
            if ucb < best_ucb:
                best_ucb, best_n, best_k = ucb, n_acc, k_err
                best_obs = k_err / n_acc
                best_cov = n_acc / n_total
    return CertificationResult(
        alpha=alpha,
        delta=delta,
        certified=False,
        selected_threshold=None,
        cal_n_total=n_total,
        cal_n_accepted=best_n,
        cal_n_errors=best_k,
        cal_observed_risk=round(best_obs, 4),
        cal_ucb=round(best_ucb, 4),
        cal_coverage=round(best_cov, 4),
    )


def evaluate_on_test(
    test_risk_scores: np.ndarray,
    test_is_wrong: np.ndarray,
    cert: CertificationResult,
) -> TestEvaluation:
    """Evaluate a certified threshold (or abstention) on held-out test trajectories."""
    scores = np.asarray(test_risk_scores, dtype=float)
    wrong = np.asarray(test_is_wrong, dtype=int)
    n_total = len(scores)

    if not cert.certified or cert.selected_threshold is None:
        return TestEvaluation(
            threshold=None,
            test_n_total=n_total,
            test_n_accepted=0,
            test_n_errors=0,
            test_observed_risk=0.0,
            test_coverage=0.0,
            test_joint_error=0.0,
            within_alpha=None,
        )

    mask = scores <= cert.selected_threshold
    n_acc = int(np.sum(mask))
    k_err = int(np.sum(wrong[mask]))
    obs_risk = (k_err / n_acc) if n_acc > 0 else 0.0
    return TestEvaluation(
        threshold=cert.selected_threshold,
        test_n_total=n_total,
        test_n_accepted=n_acc,
        test_n_errors=k_err,
        test_observed_risk=round(obs_risk, 4),
        test_coverage=round(n_acc / n_total, 4) if n_total > 0 else 0.0,
        test_joint_error=round(k_err / n_total, 4) if n_total > 0 else 0.0,
        within_alpha=bool(obs_risk <= cert.alpha),
    )
