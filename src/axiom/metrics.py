"""Evaluation metrics for Study 1: AUROC, AUPRC, Brier, ECE, paired bootstrap, and token overhead."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from axiom.receiver import ReceiverPrediction
from axiom.schema import Condition


@dataclass(frozen=True)
class ConditionMetrics:
    """Aggregated discrimination, calibration, and token-overhead metrics for one condition."""

    condition: Condition
    n: int
    error_rate: float
    auroc: float
    auprc: float
    brier: float
    ece: float
    mean_envelope_tokens: float
    overhead_pct_vs_c0: float


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute binned Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_condition_metrics(
    predictions: list[ReceiverPrediction],
    c0_mean_tokens: float | None = None,
) -> ConditionMetrics:
    """Compute discrimination, calibration, and token overhead for one condition."""
    if not predictions:
        raise ValueError("predictions must be non-empty.")

    condition = predictions[0].condition
    y_true = np.array([1 if p.is_wrong else 0 for p in predictions], dtype=int)
    y_prob = np.array([p.p_wrong for p in predictions], dtype=float)
    mean_toks = float(np.mean([p.envelope_tokens for p in predictions]))
    base_toks = c0_mean_tokens if c0_mean_tokens and c0_mean_tokens > 0 else mean_toks
    overhead_pct = ((mean_toks - base_toks) / base_toks) * 100.0 if base_toks > 0 else 0.0

    # Guard against single-class slices in small tests
    has_both_classes = len(np.unique(y_true)) == 2
    auroc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5
    auprc = float(average_precision_score(y_true, y_prob)) if has_both_classes else float(np.mean(y_true))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = expected_calibration_error(y_true, y_prob)

    return ConditionMetrics(
        condition=condition,
        n=len(predictions),
        error_rate=float(np.mean(y_true)),
        auroc=auroc,
        auprc=auprc,
        brier=brier,
        ece=ece,
        mean_envelope_tokens=mean_toks,
        overhead_pct_vs_c0=overhead_pct,
    )


def paired_bootstrap_delta(
    y_true: np.ndarray,
    scores_higher: np.ndarray,
    scores_lower: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Return (mean_delta, ci_low_95, ci_high_95, one_sided_p) for metric(higher) - metric(lower)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        deltas.append(float(metric_fn(yb, scores_higher[idx]) - metric_fn(yb, scores_lower[idx])))

    if not deltas:
        return 0.0, 0.0, 0.0, 1.0

    arr = np.array(deltas, dtype=float)
    mean_delta = float(np.mean(arr))
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
    p_one_sided = float(np.mean(arr <= 0.0))
    return mean_delta, float(ci_low), float(ci_high), p_one_sided
