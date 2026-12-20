"""Zero-cost reviewer stress tests: task-clustered bootstrap, noisy labels, cost grid, and reconciliation."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from axiom.cost_model import CostWeights
from axiom.pipeline import load_traces, normalize_answer
from axiom.policy import DelegationInput
from axiom.study2_eval import TrajectoryOutcome, evaluate_policy_track_a


def _load_preds(out_dir: Path, prefix: str, cond: str, parts: int) -> dict[str, dict]:
    id_map = json.loads((out_dir / f"{prefix}map_{cond}.json").read_text(encoding="utf-8"))
    preds: dict[str, dict] = {}
    for p in range(parts):
        for line in (out_dir / f"{prefix}out_{cond}_p{p}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                preds[id_map[row["item_id"]]] = {
                    "p_wrong": max(0.0, min(1.0, float(row["p_wrong"]))),
                    "predicted_source": str(row.get("predicted_source", "unclassified")),
                }
    return preds


def _task_clustered_bootstrap(
    traces: list,
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Cluster-bootstrap delta AUROC (A - B) resampling at the task_id level (both traces move together)."""
    by_task: dict[str, list] = {}
    for tr in traces:
        by_task.setdefault(tr.task_id, []).append(tr)
    task_ids = sorted(by_task.keys())

    y_all = np.array([int(tr.is_wrong) for tr in traces])
    sa_all = np.array([scores_a[tr.trace_id] for tr in traces])
    sb_all = np.array([scores_b[tr.trace_id] for tr in traces])
    obs = float(roc_auc_score(y_all, sa_all) - roc_auc_score(y_all, sb_all))

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        sampled_tasks = [rng.choice(task_ids) for _ in range(len(task_ids))]
        ys, sa, sb = [], [], []
        for tid in sampled_tasks:
            for tr in by_task[tid]:
                ys.append(int(tr.is_wrong))
                sa.append(scores_a[tr.trace_id])
                sb.append(scores_b[tr.trace_id])
        y_arr = np.array(ys)
        if y_arr.min() == y_arr.max():
            continue
        diffs.append(float(roc_auc_score(y_arr, sa) - roc_auc_score(y_arr, sb)))

    arr = np.array(diffs)
    p_le0 = float(np.mean(arr <= 0.0))
    return {
        "n_boot": len(arr),
        "sampling_unit": "task_id_cluster",
        "delta_auroc": round(obs, 4),
        "ci_95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(arr, 97.5)), 4),
        "p_one_sided_raw": round(p_le0, 4),
        "p_reported": "< 0.0005" if p_le0 == 0.0 else f"{p_le0:.4f}",
    }


def main() -> None:
    hp_s1 = Path("results/study1_hotpotqa_100")
    hp_s2 = Path("results/study2_hotpotqa_100")
    traces = load_traces(hp_s1 / "traces.jsonl")
    c1 = _load_preds(hp_s1, "stage2_", "C1", 4)
    c2 = _load_preds(hp_s1, "stage2_", "C2", 4)
    c3 = _load_preds(hp_s1, "stage2_", "C3", 4)
    hp_ver = {
        row["task_id"]: row
        for b in range(10)
        for line in (hp_s2 / f"verify_out_{b}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }

    # 1. Task-clustered bootstrap (Concern #16)
    boot_c3_c1 = _task_clustered_bootstrap(
        traces, {k: v["p_wrong"] for k, v in c3.items()}, {k: v["p_wrong"] for k, v in c1.items()}
    )
    boot_c3_c2 = _task_clustered_bootstrap(
        traces, {k: v["p_wrong"] for k, v in c3.items()}, {k: v["p_wrong"] for k, v in c2.items()}
    )

    outcomes = {
        tr.trace_id: TrajectoryOutcome(
            trace_id=tr.trace_id,
            initial_is_wrong=bool(tr.is_wrong),
            post_verify_is_wrong=(
                normalize_answer(str(hp_ver[tr.task_id]["verified_answer"])) != normalize_answer(tr.ground_truth)
            ),
            post_verify_p_wrong=float(hp_ver[tr.task_id]["post_verify_p_wrong"]),
            verify_tokens=180,
        )
        for tr in traces
    }

    def _make_inputs(src_override: dict[str, str] | None = None, p_override: dict[str, float] | None = None) -> list[DelegationInput]:
        return [
            DelegationInput(
                trace_id=tr.trace_id,
                sender_confidence=tr.hop_b.confidence.value,
                p_wrong_c1=c1[tr.trace_id]["p_wrong"],
                p_wrong_c3=p_override[tr.trace_id] if p_override else c3[tr.trace_id]["p_wrong"],
                predicted_source_c3=src_override[tr.trace_id] if src_override else c3[tr.trace_id]["predicted_source"],
                envelope_tokens_c1=50,
                envelope_tokens_c3=270,
            )
            for tr in traces
        ]

    # 2. Noisy uncertainty-label sweep (Concern #12)
    sources_pool = ["missing_evidence", "reasoning_uncertainty", "inherited_uncertainty", "requirement_ambiguity", "unclassified"]
    w_def = CostWeights(w_verification=2.0, w_human=10.0, wrong_accept_loss=25.0)
    m_nosrc = evaluate_policy_track_a(_make_inputs(), outcomes, "axiom_no_source", w_def, accept_threshold=0.25)

    noise_rows = []
    for rate in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        totals, escs = [], []
        n_seeds = 1 if rate == 0.0 else 20
        for s in range(n_seeds):
            rng = random.Random(1000 + s)
            ov = {}
            for tr in traces:
                orig = c3[tr.trace_id]["predicted_source"]
                if rng.random() < rate:
                    alts = [x for x in sources_pool if x != orig]
                    ov[tr.trace_id] = rng.choice(alts)
                else:
                    ov[tr.trace_id] = orig
            m = evaluate_policy_track_a(_make_inputs(src_override=ov), outcomes, "axiom_full", w_def, accept_threshold=0.25)
            totals.append(m.mean_total_loss_plus_cost)
            escs.append(m.escalate_rate)
        mean_tot = float(np.mean(totals))
        noise_rows.append(
            {
                "label_flip_rate": rate,
                "axiom_full_mean_total": round(mean_tot, 4),
                "axiom_full_mean_escalate": round(float(np.mean(escs)), 4),
                "axiom_no_source_total": round(m_nosrc.mean_total_loss_plus_cost, 4),
                "beats_no_source": mean_tot < m_nosrc.mean_total_loss_plus_cost,
            }
        )

    # 3. Dropped-dependency / false-verified simulation on corrupt_upstream_claim (Concern #11)
    # If an agent omits upstream dependency cues on corrupt_upstream_claim, its C3 score falls back to C2 score.
    p_dropped_dep = {
        tr.trace_id: (c2[tr.trace_id]["p_wrong"] if tr.injection_mode == "corrupt_upstream_claim" else c3[tr.trace_id]["p_wrong"])
        for tr in traces
    }
    m_full_clean = evaluate_policy_track_a(_make_inputs(), outcomes, "axiom_full", w_def, accept_threshold=0.25)
    m_full_dropped = evaluate_policy_track_a(_make_inputs(p_override=p_dropped_dep), outcomes, "axiom_full", w_def, accept_threshold=0.25)
    dep_perturbation = {
        "clean_c3_total": m_full_clean.mean_total_loss_plus_cost,
        "clean_c3_risk": m_full_clean.selective_risk,
        "dropped_upstream_total": m_full_dropped.mean_total_loss_plus_cost,
        "dropped_upstream_risk": m_full_dropped.selective_risk,
        "delta_total": round(m_full_dropped.mean_total_loss_plus_cost - m_full_clean.mean_total_loss_plus_cost, 4),
        "delta_risk": round(m_full_dropped.selective_risk - m_full_clean.selective_risk, 4),
    }

    # 4. 3x3x3 cost-model grid (Concern #20)
    wins_vs_b4 = 0
    wins_vs_nosrc = 0
    total_cells = 0
    grid_rows = []
    for w_v in (1.0, 2.0, 4.0):
        for w_h in (5.0, 10.0, 20.0):
            for loss_w in (15.0, 25.0, 40.0):
                w = CostWeights(w_verification=w_v, w_human=w_h, wrong_accept_loss=loss_w)
                inps = _make_inputs()
                ma = evaluate_policy_track_a(inps, outcomes, "axiom_full", w, accept_threshold=0.25)
                mb = evaluate_policy_track_a(inps, outcomes, "verifier_first", w, accept_threshold=0.25)
                mn = evaluate_policy_track_a(inps, outcomes, "axiom_no_source", w, accept_threshold=0.25)
                total_cells += 1
                if ma.mean_total_loss_plus_cost < mb.mean_total_loss_plus_cost:
                    wins_vs_b4 += 1
                if ma.mean_total_loss_plus_cost < mn.mean_total_loss_plus_cost:
                    wins_vs_nosrc += 1
                grid_rows.append(
                    {
                        "w_v": w_v,
                        "w_h": w_h,
                        "L_wrong": loss_w,
                        "axiom_full": ma.mean_total_loss_plus_cost,
                        "verifier_first_b4": mb.mean_total_loss_plus_cost,
                        "axiom_no_source": mn.mean_total_loss_plus_cost,
                    }
                )

    out_dir = Path("results/reviewer_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "task_clustered_bootstrap": {"C3_vs_C1": boot_c3_c1, "C3_vs_C2": boot_c3_c2},
        "noisy_uncertainty_label_sweep": noise_rows,
        "dropped_dependency_perturbation": dep_perturbation,
        "cost_grid_3x3x3": {
            "total_cells": total_cells,
            "axiom_beats_selective_b4": wins_vs_b4,
            "axiom_beats_no_source": wins_vs_nosrc,
            "cells": grid_rows,
        },
    }
    (out_dir / "stress_tests_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== 1. Task-Clustered Bootstrap (2,000 task_id resamples) ===")
    print(f"  C3 vs C1: dAUROC={boot_c3_c1['delta_auroc']:+.4f} CI [{boot_c3_c1['ci_95_low']:.4f}, {boot_c3_c1['ci_95_high']:.4f}] p {boot_c3_c1['p_reported']}")
    print(f"  C3 vs C2: dAUROC={boot_c3_c2['delta_auroc']:+.4f} CI [{boot_c3_c2['ci_95_low']:.4f}, {boot_c3_c2['ci_95_high']:.4f}] p {boot_c3_c2['p_reported']}")
    print("\n=== 2. Noisy Uncertainty-Label Sweep (HotpotQA, 20 seeds) ===")
    for r in noise_rows:
        print(f"  flip={r['label_flip_rate']:.0%} | axiom_full={r['axiom_full_mean_total']:.4f} (esc={r['axiom_full_mean_escalate']:.3f}) vs no_src={r['axiom_no_source_total']:.4f} | win={r['beats_no_source']}")
    print("\n=== 3. Dropped-Dependency Perturbation (corrupt_upstream falls back to C2) ===")
    print(f"  clean: total={dep_perturbation['clean_c3_total']:.4f} risk={dep_perturbation['clean_c3_risk']:.4f}")
    print(f"  dropped: total={dep_perturbation['dropped_upstream_total']:.4f} risk={dep_perturbation['dropped_upstream_risk']:.4f} (dTotal={dep_perturbation['delta_total']:+.4f}, dRisk={dep_perturbation['delta_risk']:+.4f})")
    print(f"\n=== 4. 3x3x3 Cost-Model Grid (27 cells) ===")
    print(f"  axiom_full beats selective B4: {wins_vs_b4}/{total_cells}")
    print(f"  axiom_full beats axiom_no_source: {wins_vs_nosrc}/{total_cells}")


if __name__ == "__main__":
    main()
