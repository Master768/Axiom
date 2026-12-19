"""Grade the 53 repaired HumanEval+ solutions and evaluate Study 2 with test-driven code repair."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from evalplus.data import get_human_eval_plus

from axiom.cost_model import CostWeights
from axiom.pipeline import load_traces
from axiom.policy import DelegationInput, PolicyName
from axiom.schema import estimate_tokens, project_condition
from axiom.study2_eval import TrajectoryOutcome, evaluate_policy_track_a
from experiments.eval_humaneval_plus import grade_candidate


def _load_s2_preds(out: Path, trace_by_id: dict, cond: str) -> dict[str, dict]:
    id_map = json.loads((out / f"he_s2_map_{cond}.json").read_text(encoding="utf-8"))
    preds: dict[str, dict] = {}
    for part in range(2):
        for line in (out / f"he_s2_out_{cond}_p{part}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = id_map[row["item_id"]]
            tr = trace_by_id[tid]
            preds[tid] = {
                "p_wrong": max(0.0, min(1.0, float(row["p_wrong"]))),
                "predicted_source": str(row.get("predicted_source", "unclassified")),
                "envelope_tokens": estimate_tokens(project_condition(tr.hop_b, cond)),
            }
    return preds


def main() -> None:
    out = Path("results/humaneval_plus_50")
    probs = get_human_eval_plus()
    traces = load_traces(out / "traces.jsonl")
    trace_by_id = {tr.trace_id: tr for tr in traces}
    grades = {g["task_id"]: g for g in json.loads((out / "he_base_plus_grades.json").read_text(encoding="utf-8"))}

    repairs: dict[str, str] = {}
    for b in range(3):
        for line in (out / f"repair_out_{b}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                repairs[row["trace_id"]] = row["repaired_code"]

    repair_grades = {}
    repaired_base_ok = repaired_plus_ok = 0
    for tid, code in repairs.items():
        tr = trace_by_id[tid]
        b_ok, p_ok, det = grade_candidate(probs[tr.task_id], code, timeout_s=5.0)
        repair_grades[tid] = {"base_passed": b_ok, "plus_passed": p_ok, "detail": det}
        repaired_base_ok += int(b_ok)
        repaired_plus_ok += int(p_ok)

    (out / "he_repair_grades.json").write_text(json.dumps(repair_grades, indent=2), encoding="utf-8")
    print(f"Repaired {len(repairs)} failing traces: base_passed={repaired_base_ok}/{len(repairs)}, plus_passed={repaired_plus_ok}/{len(repairs)}")

    # Build TrajectoryOutcome where Verify runs base_input tests AND repairs failing code
    verify_outcomes: dict[str, TrajectoryOutcome] = {}
    for tr in traces:
        if tr.trace_id in repair_grades:
            rg = repair_grades[tr.trace_id]
            post_wrong = not bool(rg["plus_passed"])
            post_p = 0.05 if rg["base_passed"] else 0.95
            v_toks = 250  # Repair LLM call
        else:
            # Already passed base_input -> no repair call needed
            base_ok = bool(grades[tr.task_id]["base_passed"]) if tr.injection_mode == "none" else True
            post_wrong = tr.is_wrong
            post_p = 0.05 if base_ok else 0.95
            v_toks = 0
        verify_outcomes[tr.trace_id] = TrajectoryOutcome(
            trace_id=tr.trace_id,
            initial_is_wrong=tr.is_wrong,
            post_verify_is_wrong=post_wrong,
            post_verify_p_wrong=post_p,
            verify_tokens=v_toks,
        )

    c1 = _load_s2_preds(out, trace_by_id, "C1")
    c3 = _load_s2_preds(out, trace_by_id, "C3")
    inputs_std = [
        DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=c1[tr.trace_id]["p_wrong"],
            p_wrong_c3=c3[tr.trace_id]["p_wrong"],
            predicted_source_c3=c3[tr.trace_id]["predicted_source"],
            envelope_tokens_c1=c1[tr.trace_id]["envelope_tokens"],
            envelope_tokens_c3=c3[tr.trace_id]["envelope_tokens"],
            has_deterministic_verifier=False,
        )
        for tr in traces
    ]
    inputs_det = [
        DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=c1[tr.trace_id]["p_wrong"],
            p_wrong_c3=c3[tr.trace_id]["p_wrong"],
            predicted_source_c3=c3[tr.trace_id]["predicted_source"],
            envelope_tokens_c1=c1[tr.trace_id]["envelope_tokens"],
            envelope_tokens_c3=c3[tr.trace_id]["envelope_tokens"],
            has_deterministic_verifier=True,
        )
        for tr in traces
    ]

    w = CostWeights(w_verification=2.0, w_human=10.0, wrong_accept_loss=25.0)
    policies: tuple[PolicyName, ...] = ("fixed_confidence", "calibrated_confidence", "verifier_first", "axiom_no_source", "axiom_full")
    rows = []
    for pol in policies:
        inp = inputs_det if pol == "verifier_first" else inputs_std
        rows.append(asdict(evaluate_policy_track_a(inp, verify_outcomes, pol, w, accept_threshold=0.25)))

    summary = {
        "n_traces": len(traces),
        "n_repaired_attempted": len(repairs),
        "repair_base_passed": repaired_base_ok,
        "repair_plus_passed": repaired_plus_ok,
        "weights": asdict(w),
        "study2_with_repair": rows,
    }
    (out / "humaneval_repair_study2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
