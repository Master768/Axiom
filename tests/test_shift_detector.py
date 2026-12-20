"""Unit tests for runtime distribution-shift detector (#14)."""

from __future__ import annotations

import numpy as np

from axiom.shift_detector import check_distribution_shift, population_stability_index


def test_in_distribution_does_not_halt() -> None:
    rng = np.random.default_rng(42)
    cal = rng.beta(2, 5, size=100)
    inc = rng.beta(2, 5, size=100)
    rep = check_distribution_shift(cal, inc)
    assert rep.halt_certification is False
    assert rep.psi < 0.25


def test_severe_shift_halts_certification() -> None:
    rng = np.random.default_rng(42)
    cal = rng.beta(1.5, 8, size=100)
    inc = rng.beta(8, 1.5, size=100)
    rep = check_distribution_shift(cal, inc)
    assert rep.halt_certification is True
    assert rep.ks_pvalue < 0.01
    assert rep.psi >= 0.25


def test_psi_zero_for_identical_arrays() -> None:
    arr = np.linspace(0.05, 0.95, 50)
    assert abs(population_stability_index(arr, arr)) < 1e-9
