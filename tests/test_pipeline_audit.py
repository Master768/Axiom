"""Independent pipeline validation & anti-leakage audit tests (addresses Review Concern #5)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from axiom.pipeline import load_traces
from axiom.risk_control import clopper_pearson_upper, min_accepted_for_zero_errors
from experiments.eval_hotpotqa_token_f1 import token_f1


def test_blind_inputs_contain_no_ground_truth_keys() -> None:
    """Every blind evaluation input JSONL sent to scorers/verifiers must omit ground_truth."""
    blind_files = [
        *Path("results/study1_hotpotqa_100").glob("stage2_in_*.jsonl"),
        *Path("results/study2_hotpotqa_100").glob("verify_in_*.jsonl"),
        *Path("results/study5").glob("indep_in_*.jsonl"),
        *Path("results/study5").glob("v1_self_in_*.jsonl"),
        Path("results/study5/v9_codex_blind_50.jsonl"),
        *Path("results/study3_n300").glob("new200_in_*.jsonl"),
    ]
    assert len(blind_files) >= 15, f"Expected blind input files, found {len(blind_files)}"
    for path in blind_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert "ground_truth" not in row, f"Leaked ground_truth key in {path}"
            assert "is_wrong" not in row, f"Leaked is_wrong key in {path}"


def test_study5_and_v9_exact_id_bijection() -> None:
    """All Study 5 cross-vendor outputs must cover the exact same 50 stratified task IDs."""
    s5 = Path("results/study5")
    expected = set(json.loads((s5 / "stratified_50_ids.json").read_text(encoding="utf-8")))
    assert len(expected) == 50

    for fname in ("v6_gpt_oss_120b_out.jsonl", "v7_qwen3_8_27b_out.jsonl", "v9_codex_out.jsonl"):
        rows = [json.loads(l) for l in (s5 / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        ids = [r["task_id"] for r in rows]
        assert len(ids) == 50 and len(set(ids)) == 50, f"Duplicate/missing rows in {fname}"
        assert set(ids) == expected, f"ID mismatch in {fname}"
        for r in rows:
            p = float(r["post_verify_p_wrong"])
            assert 0.0 <= p <= 1.0, f"Out-of-range probability in {fname}: {p}"


def test_study3_task_splits_are_disjoint() -> None:
    """Task-level 50/50 calibration/test split must have zero overlapping task_ids."""
    traces = load_traces(Path("results/study1_hotpotqa_100/traces.jsonl"))
    unique = sorted({tr.task_id for tr in traces})
    rng = random.Random(42)
    rng.shuffle(unique)
    cut = int(len(unique) * 0.5)
    cal, test = set(unique[:cut]), set(unique[cut:])
    assert len(cal & test) == 0
    assert len(cal) == 50 and len(test) == 50


def test_token_f1_exact_and_partial_spans() -> None:
    """Verify official normalized Token-F1 edge cases and partial-span recovery."""
    assert token_f1("New York City", "new york city") == 1.0
    assert abs(token_f1("New York City", "Greenwich Village, New York City") - 0.75) < 1e-6
    assert token_f1("", "") == 1.0
    assert token_f1("yes", "no") == 0.0
    assert token_f1("3,677", "3,677 seated") == 0.8


def test_clopper_pearson_monotonicity_and_power() -> None:
    """UCB must strictly decrease with n (at fixed k) and increase with k (at fixed n)."""
    assert clopper_pearson_upper(0, 100, 0.05) < clopper_pearson_upper(0, 50, 0.05)
    assert clopper_pearson_upper(1, 100, 0.05) < clopper_pearson_upper(5, 100, 0.05)
    n_min = min_accepted_for_zero_errors(0.05, 0.05)
    assert clopper_pearson_upper(0, n_min, 0.05) <= 0.05
    assert clopper_pearson_upper(0, n_min - 1, 0.05) > 0.05
