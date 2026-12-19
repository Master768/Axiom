"""Study 4: Head-to-head comparison of AXIOM vs. the strong Verifier-First baseline (B4)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from axiom.cost_model import CostWeights
from axiom.pipeline import load_traces, normalize_answer
from axiom.policy import DelegationInput, choose_initial_action
from axiom.study2_eval import TrajectoryOutcome, evaluate_policy_track_a


def _load_preds(out_dir: Path, prefix: str, cond: str, parts: int) -> dict[str, dict]:
    id_map = json.loads((out_dir / f"{prefix}map_{cond}.json").read_text(encoding="utf-8"))
    preds: dict[str, dict] = {}
    for p in range(parts):
        for line in (out_dir / f"{prefix}out_{cond}_p{p}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            preds[id_map[row["item_id"]]] = {
                "p_wrong": max(0.0, min(1.0, float(row["p_wrong"]))),
                "predicted_source": str(row.get("predicted_source", "unclassified")),
            }
    return preds


def _eval_sweep(
    inputs: list[DelegationInput],
    outcomes: dict[str, TrajectoryOutcome],
    policies: tuple[str, ...],
    w_v_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0),
) -> list[dict]:
    rows = []
    for w_v in w_v_grid:
        w = CostWeights(w_verification=w_v, w_human=10.0, wrong_accept_loss=25.0)
        entry: dict = {"w_v": w_v, "policies": {}}
        for pol in policies:
            m = evaluate_policy_track_a(
                inputs=inputs,
                outcomes=outcomes,
                policy=pol,  # type: ignore[arg-type]
                weights=w,
                accept_threshold=0.25,
            )
            entry["policies"][pol] = asdict(m)
        entry["delta_total_axiom_minus_vf"] = round(
            entry["policies"]["axiom_full"]["mean_total_loss_plus_cost"]
            - entry["policies"]["verifier_first"]["mean_total_loss_plus_cost"],
            4,
        )
        entry["axiom_beats_vf"] = entry["delta_total_axiom_minus_vf"] < 0
        rows.append(entry)
    return rows


def main() -> None:
    # Load HotpotQA Study 1 + Study 2 artifacts
    hp_s1 = Path("results/study1_hotpotqa_100")
    hp_s2 = Path("results/study2_hotpotqa_100")
    hp_traces = load_traces(hp_s1 / "traces.jsonl")
    hp_c1 = _load_preds(hp_s1, "stage2_", "C1", 4)
    hp_c3 = _load_preds(hp_s1, "stage2_", "C3", 4)
    hp_ver = {
        row["task_id"]: row
        for b in range(10)
        for line in (hp_s2 / f"verify_out_{b}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }

    hp_inputs = [
        DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=hp_c1[tr.trace_id]["p_wrong"],
            p_wrong_c3=hp_c3[tr.trace_id]["p_wrong"],
            predicted_source_c3=hp_c3[tr.trace_id]["predicted_source"],
            envelope_tokens_c1=50,
            envelope_tokens_c3=270,
        )
        for tr in hp_traces
    ]
    hp_outcomes = {
        tr.trace_id: TrajectoryOutcome(
            trace_id=tr.trace_id,
            initial_is_wrong=bool(tr.is_wrong),
            post_verify_is_wrong=(
                normalize_answer(str(hp_ver[tr.task_id]["verified_answer"])) != normalize_answer(tr.ground_truth)
            ),
            post_verify_p_wrong=float(hp_ver[tr.task_id]["post_verify_p_wrong"]),
            verify_tokens=180,
        )
        for tr in hp_traces
    }

    # Load HumanEval+ with repair artifacts
    he_dir = Path("results/humaneval_plus_50")
    he_traces = load_traces(he_dir / "traces.jsonl")
    he_c1 = _load_preds(he_dir, "he_s2_", "C1", 2)
    he_c3 = _load_preds(he_dir, "he_s2_", "C3", 2)
    he_base = {g["task_id"]: g for g in json.loads((he_dir / "he_base_plus_grades.json").read_text(encoding="utf-8"))}
    he_rep = json.loads((he_dir / "he_repair_grades.json").read_text(encoding="utf-8"))

    he_inputs = [
        DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=he_c1[tr.trace_id]["p_wrong"],
            p_wrong_c3=he_c3[tr.trace_id]["p_wrong"],
            predicted_source_c3=he_c3[tr.trace_id]["predicted_source"],
            envelope_tokens_c1=180,
            envelope_tokens_c3=310,
        )
        for tr in he_traces
    ]
    he_outcomes: dict[str, TrajectoryOutcome] = {}
    for tr in he_traces:
        if tr.trace_id in he_rep:
            rg = he_rep[tr.trace_id]
            he_outcomes[tr.trace_id] = TrajectoryOutcome(
                trace_id=tr.trace_id,
                initial_is_wrong=bool(tr.is_wrong),
                post_verify_is_wrong=not bool(rg["plus_passed"]),
                post_verify_p_wrong=0.05 if rg["base_passed"] else 0.95,
                verify_tokens=200,
            )
        else:
            b_ok = bool(he_base[tr.task_id]["base_passed"]) if tr.injection_mode == "none" else True
            he_outcomes[tr.trace_id] = TrajectoryOutcome(
                trace_id=tr.trace_id,
                initial_is_wrong=bool(tr.is_wrong),
                post_verify_is_wrong=bool(tr.is_wrong),
                post_verify_p_wrong=0.05 if b_ok else 0.95,
                verify_tokens=0,
            )

    hp_sweep = _eval_sweep(
        hp_inputs,
        hp_outcomes,
        ("calibrated_confidence", "verifier_first", "axiom_no_source", "axiom_full"),
    )
    he_sweep = _eval_sweep(
        he_inputs,
        he_outcomes,
        ("calibrated_confidence", "verifier_first", "axiom_no_source", "axiom_full"),
    )

    # Action routing breakdown at default w_v=2.0
    w2 = CostWeights(w_verification=2.0, w_human=10.0, wrong_accept_loss=25.0)
    hp_action_counts: dict[str, int] = {"Accept": 0, "Verify": 0, "Escalate": 0}
    for inp in hp_inputs:
        hp_action_counts[choose_initial_action(inp, "axiom_full", w2, accept_threshold=0.25)] += 1

    s3 = json.loads(Path("results/study3/study3_summary.json").read_text(encoding="utf-8"))

    out_dir = Path("results/study4")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "hotpotqa_wv_crossover": hp_sweep,
        "humaneval_repair_wv_crossover": he_sweep,
        "hotpotqa_axiom_full_actions_wv2": hp_action_counts,
        "b5_propuq_mas_status": {
            "repo": "yaokunliu/PropUQ-MAS",
            "arxiv": "2608.22130",
            "venue": "EMNLP 2026",
            "executed": False,
            "reason": "No OPENAI_API_KEY configured in this environment; deferred to external API benchmark run.",
        },
        "study3_matched_risk_reference": {
            "hotpotqa_alpha_0_40": {
                "C1": next(r for r in s3["hotpotqa_50_50_task_split"]["methods"]["C1_confidence"] if r["alpha"] == 0.4),
                "C3": next(r for r in s3["hotpotqa_50_50_task_split"]["methods"]["C3_axiom_envelope"] if r["alpha"] == 0.4),
                "axiom_full": next(r for r in s3["hotpotqa_50_50_task_split"]["methods"]["axiom_full_trajectory"] if r["alpha"] == 0.4),
            },
            "humaneval_alpha_0_10": {
                "C1": next(r for r in s3["humaneval_plus_50_50_task_split"]["methods"]["C1_confidence"] if r["alpha"] == 0.1),
                "axiom_full_with_repair": next(r for r in s3["humaneval_plus_50_50_task_split"]["methods"]["axiom_full_with_repair"] if r["alpha"] == 0.1),
            },
        },
    }
    (out_dir / "study4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Study 4: HotpotQA w_v Crossover (AXIOM vs Verifier-First B4) ===")
    for r in hp_sweep:
        af = r["policies"]["axiom_full"]
        vf = r["policies"]["verifier_first"]
        print(
            f"  w_v={r['w_v']:>3.1f} | axiom_full={af['mean_total_loss_plus_cost']:6.3f} (ver={af['verify_rate']:.2f}, esc={af['escalate_rate']:.2f}) "
            f"| vf={vf['mean_total_loss_plus_cost']:6.3f} (ver={vf['verify_rate']:.2f}, esc={vf['escalate_rate']:.2f}) "
            f"| diff={r['delta_total_axiom_minus_vf']:+7.3f} win={r['axiom_beats_vf']}"
        )

    print("\n=== Study 4: HumanEval+ w/ Repair w_v Crossover (AXIOM vs Verifier-First B4) ===")
    for r in he_sweep:
        af = r["policies"]["axiom_full"]
        vf = r["policies"]["verifier_first"]
        print(
            f"  w_v={r['w_v']:>3.1f} | axiom_full={af['mean_total_loss_plus_cost']:6.3f} (ver={af['verify_rate']:.2f}, esc={af['escalate_rate']:.2f}) "
            f"| vf={vf['mean_total_loss_plus_cost']:6.3f} (ver={vf['verify_rate']:.2f}, esc={vf['escalate_rate']:.2f}) "
            f"| diff={r['delta_total_axiom_minus_vf']:+7.3f} win={r['axiom_beats_vf']}"
        )


if __name__ == "__main__":
    main()
