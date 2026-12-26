"""Runtime distribution-shift detector (two-sample KS test + PSI) to halt invalid certifications."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ShiftReport:
    """Result of comparing incoming risk scores against the calibration reference."""

    ks_statistic: float
    ks_pvalue: float
    psi: float
    halt_certification: bool
    reason: str


def population_stability_index(ref: np.ndarray, cur: np.ndarray, n_bins: int = 5, eps: float = 1e-4) -> float:
    """Compute PSI between reference (calibration) and current (incoming) scores in [0, 1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ref_hist, _ = np.histogram(np.clip(ref, 0.0, 1.0), bins=edges)
    cur_hist, _ = np.histogram(np.clip(cur, 0.0, 1.0), bins=edges)
    ref_pct = np.clip(ref_hist / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_hist / max(len(cur), 1), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def check_distribution_shift(
    cal_scores: np.ndarray,
    incoming_scores: np.ndarray,
    alpha_ks: float = 0.01,
    psi_threshold: float = 0.25,
) -> ShiftReport:
    """Detect covariate/score shift and return halt_certification=True if calibration assumptions break."""
    ref = np.asarray(cal_scores, dtype=float)
    cur = np.asarray(incoming_scores, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("Calibration and incoming score arrays must be non-empty.")

    from scipy.stats import ks_2samp

    ks_res = ks_2samp(ref, cur)
    psi = population_stability_index(ref, cur)

    if ks_res.pvalue < alpha_ks or psi >= psi_threshold:
        reasons = []
        if ks_res.pvalue < alpha_ks:
            reasons.append(f"KS p={ks_res.pvalue:.2e} < {alpha_ks}")
        if psi >= psi_threshold:
            reasons.append(f"PSI={psi:.3f} >= {psi_threshold}")
        return ShiftReport(
            ks_statistic=round(float(ks_res.statistic), 4),
            ks_pvalue=float(ks_res.pvalue),
            psi=round(psi, 4),
            halt_certification=True,
            reason="; ".join(reasons),
        )

    return ShiftReport(
        ks_statistic=round(float(ks_res.statistic), 4),
        ks_pvalue=float(ks_res.pvalue),
        psi=round(psi, 4),
        halt_certification=False,
        reason="in_distribution",
    )
