"""Evaluate Study 2 (and threshold Pareto sweep) on the 100-task real HotpotQA dataset."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from axiom.cost_model import CostWeights
from axiom.pipeline import load_traces, normalize_answer
from axiom.policy import DelegationInput, PolicyName
from axiom.schema import estimate_tokens, project_condition
from axiom.study2_eval import TrajectoryOutcome, evaluate_policy_track_a

POLICIES: tuple[PolicyName, ...] = (
    "fixed_confidence",
    "calibrated_confidence",
    "verifier_first",
    "axiom_no_source",
    "axiom_full",
)


def _load_s2_preds(s1_out: Path, trace_by_id: dict, cond: str) -> dict[str, dict]:
    id_map = json.loads((s1_out / f"stage2_map_{cond}.json").read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for part in range(4):
        for line in (s1_out / f"stage2_out_{cond}_p{part}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = id_map[row["item_id"]]
            tr = trace_by_id[tid]
            out[tid] = {
                "p_wrong": max(0.0, min(1.0, float(row["p_wrong"]))),
                "predicted_source": str(row.get("predicted_source", "unclassified")),
                "envelope_tokens": estimate_tokens(project_condition(tr.hop_b, cond)),
            }
    return out


def main() -> None:
    s1_out = Path("results/study1_hotpotqa_100")
    s2_out = Path("results/study2_hotpotqa_100")
    traces = load_traces(s1_out / "traces.jsonl")
    trace_by_id = {tr.trace_id: tr for tr in traces}

    c1 = _load_s2_preds(s1_out, trace_by_id, "C1")
    c3 = _load_s2_preds(s1_out, trace_by_id, "C3")

    ver_by_task = {}
    for b in range(10):
        for line in (s2_out / f"verify_out_{b}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                ver_by_task[row["task_id"]] = row

    outcomes = {
        tr.trace_id: TrajectoryOutcome(
            trace_id=tr.trace_id,
            initial_is_wrong=tr.is_wrong,
            post_verify_is_wrong=normalize_answer(str(ver_by_task[tr.task_id]["verified_answer"]))
            != normalize_answer(tr.ground_truth),
            post_verify_p_wrong=max(0.0, min(1.0, float(ver_by_task[tr.task_id]["post_verify_p_wrong"]))),
            verify_tokens=200,
        )
        for tr in traces
    }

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
    inputs_vf_all = [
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

    w = CostWeights()
    pareto = {}
    for thr in (0.05, 0.10, 0.15, 0.25):
        rows = [asdict(evaluate_policy_track_a(inputs_std, outcomes, pol, w, accept_threshold=thr)) for pol in POLICIES]
        vf_all = asdict(evaluate_policy_track_a(inputs_vf_all, outcomes, "verifier_first", w, accept_threshold=thr))
        vf_all["policy"] = "verifier_all"
        rows.append(vf_all)
        pareto[str(thr)] = rows

    (s2_out / "study2_pareto.json").write_text(json.dumps(pareto, indent=2), encoding="utf-8")
    for thr, rows in pareto.items():
        print(f"=== accept_threshold={thr} ===")
        for r in rows:
            print(
                f"  {r['policy']:22s} | cov={r['accept_coverage']:.3f} | risk={r['selective_risk']:.3f} "
                f"| e2e_ok={r['end_to_end_correctness']:.3f} | ver={r['verify_rate']:.3f} "
                f"| esc={r['escalate_rate']:.3f} | op_cost={r['mean_operational_cost']:.2f} "
                f"| total={r['mean_total_loss_plus_cost']:.2f}"
            )


if __name__ == "__main__":
    main()
