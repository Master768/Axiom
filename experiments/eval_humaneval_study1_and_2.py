"""Evaluate Study 1 (C0-C3) and Study 2 (deterministic base-test Verify) on 100 HumanEval+ traces."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from axiom.cost_model import CostWeights
from axiom.metrics import compute_condition_metrics, paired_bootstrap_delta
from axiom.pipeline import load_traces
from axiom.policy import DelegationInput, PolicyName
from axiom.receiver import ReceiverPrediction
from axiom.schema import estimate_tokens, project_condition
from axiom.study2_eval import TrajectoryOutcome, evaluate_policy_track_a
from experiments.eval_humaneval_plus import grade_candidate

from evalplus.data import get_human_eval_plus


def _load_he_preds(out: Path, trace_by_id: dict, cond: str) -> dict[str, ReceiverPrediction]:
    id_map = json.loads((out / f"he_s2_map_{cond}.json").read_text(encoding="utf-8"))
    preds: dict[str, ReceiverPrediction] = {}
    for part in range(2):
        for line in (out / f"he_s2_out_{cond}_p{part}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = id_map[row["item_id"]]
            tr = trace_by_id[tid]
            proj = project_condition(tr.hop_b, cond)
            preds[tid] = ReceiverPrediction(
                trace_id=tid,
                condition=cond,  # type: ignore[arg-type]
                p_wrong=max(0.0, min(1.0, float(row["p_wrong"]))),
                predicted_source=str(row.get("predicted_source", "unclassified")),
                prompt_tokens=estimate_tokens(proj),
                envelope_tokens=estimate_tokens(proj),
                is_wrong=tr.is_wrong,
            )
    assert len(preds) == 100, f"{cond} has {len(preds)}"
    return preds


def main() -> None:
    out = Path("results/humaneval_plus_50")
    traces = load_traces(out / "traces.jsonl")
    trace_by_id = {tr.trace_id: tr for tr in traces}
    ordered_ids = [tr.trace_id for tr in traces]
    probs = get_human_eval_plus()

    # Study 1
    preds_by_cond = {c: [_load_he_preds(out, trace_by_id, c)[tid] for tid in ordered_ids] for c in ("C0", "C1", "C2", "C3")}
    c0_toks = compute_condition_metrics(preds_by_cond["C0"]).mean_envelope_tokens
    s1_rows = []
    for cond in ("C0", "C1", "C2", "C3"):
        m = compute_condition_metrics(preds_by_cond[cond], c0_mean_tokens=c0_toks)
        s1_rows.append(asdict(m))

    clean_idx = [i for i, tr in enumerate(traces) if tr.injection_mode == "none"]
    clean_slice = {
        cond: asdict(compute_condition_metrics([preds_by_cond[cond][i] for i in clean_idx], c0_mean_tokens=c0_toks))
        for cond in ("C0", "C1", "C2", "C3")
    }

    y_true = np.array([1 if p.is_wrong else 0 for p in preds_by_cond["C3"]], dtype=int)
    s_c1 = np.array([p.p_wrong for p in preds_by_cond["C1"]], dtype=float)
    s_c2 = np.array([p.p_wrong for p in preds_by_cond["C2"]], dtype=float)
    s_c3 = np.array([p.p_wrong for p in preds_by_cond["C3"]], dtype=float)
    d31 = paired_bootstrap_delta(y_true, s_c3, s_c1, metric_fn=roc_auc_score, n_boot=2000)
    d32 = paired_bootstrap_delta(y_true, s_c3, s_c2, metric_fn=roc_auc_score, n_boot=2000)

    # Study 2: deterministic Python base_input test execution as Verify
    grades = {g["task_id"]: g for g in json.loads((out / "he_base_plus_grades.json").read_text(encoding="utf-8"))}
    verify_outcomes: dict[str, TrajectoryOutcome] = {}
    for tr in traces:
        if tr.injection_mode == "none":
            base_ok = bool(grades[tr.task_id]["base_passed"])
        else:
            base_ok, _, _ = grade_candidate(probs[tr.task_id], tr.hop_b.claim.content)
        # Pure deterministic gate: if base_input passes, Verify accepts (post_p=0.05); if fails, rejects/escalates (post_p=0.95)
        verify_outcomes[tr.trace_id] = TrajectoryOutcome(
            trace_id=tr.trace_id,
            initial_is_wrong=tr.is_wrong,
            post_verify_is_wrong=tr.is_wrong,
            post_verify_p_wrong=0.05 if base_ok else 0.95,
            verify_tokens=0,  # Local deterministic unit-test execution uses 0 LLM tokens
        )

    c1_map = {p.trace_id: p for p in preds_by_cond["C1"]}
    c3_map = {p.trace_id: p for p in preds_by_cond["C3"]}
    inputs_std = [
        DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=c1_map[tr.trace_id].p_wrong,
            p_wrong_c3=c3_map[tr.trace_id].p_wrong,
            predicted_source_c3=c3_map[tr.trace_id].predicted_source,
            envelope_tokens_c1=c1_map[tr.trace_id].envelope_tokens,
            envelope_tokens_c3=c3_map[tr.trace_id].envelope_tokens,
            has_deterministic_verifier=False,
        )
        for tr in traces
    ]
    inputs_det = [
        DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=c1_map[tr.trace_id].p_wrong,
            p_wrong_c3=c3_map[tr.trace_id].p_wrong,
            predicted_source_c3=c3_map[tr.trace_id].predicted_source,
            envelope_tokens_c1=c1_map[tr.trace_id].envelope_tokens,
            envelope_tokens_c3=c3_map[tr.trace_id].envelope_tokens,
            has_deterministic_verifier=True,
        )
        for tr in traces
    ]

    # For code unit-test execution, deterministic test cost is smaller than human escalation (w_v=0.5, w_h=10.0)
    w = CostWeights(w_verification=0.5, w_human=10.0, wrong_accept_loss=25.0)
    policies: tuple[PolicyName, ...] = ("fixed_confidence", "calibrated_confidence", "verifier_first", "axiom_no_source", "axiom_full")
    s2_rows = []
    for pol in policies:
        inp = inputs_det if pol == "verifier_first" else inputs_std
        s2_rows.append(asdict(evaluate_policy_track_a(inp, verify_outcomes, pol, w, accept_threshold=0.25)))

    summary = {
        "study1_all_100": s1_rows,
        "study1_natural_50": clean_slice,
        "study1_auroc_delta_c3_vs_c1": {"mean": round(d31[0], 4), "ci95": [round(d31[1], 4), round(d31[2], 4)], "p": round(d31[3], 4)},
        "study1_auroc_delta_c3_vs_c2": {"mean": round(d32[0], 4), "ci95": [round(d32[1], 4), round(d32[2], 4)], "p": round(d32[3], 4)},
        "study2_humaneval_plus_100": s2_rows,
    }
    (out / "humaneval_study1_2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
