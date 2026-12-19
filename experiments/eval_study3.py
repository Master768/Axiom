"""Run Study 3: trajectory-level selective risk certification & distribution-shift tests."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from axiom.cost_model import CostWeights
from axiom.pipeline import load_traces, normalize_answer
from axiom.policy import DelegationInput, choose_initial_action
from axiom.risk_control import (
    certify_frozen_threshold,
    evaluate_on_test,
    min_accepted_for_zero_errors,
)


def _load_preds(out_dir: Path, prefix: str, trace_by_id: dict, cond: str, parts: int) -> dict[str, dict]:
    id_map = json.loads((out_dir / f"{prefix}map_{cond}.json").read_text(encoding="utf-8"))
    preds: dict[str, dict] = {}
    for p in range(parts):
        for line in (out_dir / f"{prefix}out_{cond}_p{p}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = id_map[row["item_id"]]
            preds[tid] = {
                "p_wrong": max(0.0, min(1.0, float(row["p_wrong"]))),
                "predicted_source": str(row.get("predicted_source", "unclassified")),
            }
    return preds


def _task_level_split(task_ids: list[str], seed: int = 42, cal_frac: float = 0.5) -> tuple[set[str], set[str]]:
    unique = sorted(set(task_ids))
    rng = random.Random(seed)
    rng.shuffle(unique)
    cut = int(len(unique) * cal_frac)
    return set(unique[:cut]), set(unique[cut:])


def _eval_alphas(
    cal_scores: np.ndarray,
    cal_wrong: np.ndarray,
    test_scores: np.ndarray,
    test_wrong: np.ndarray,
    alphas: tuple[float, ...],
) -> list[dict]:
    rows = []
    for alpha in alphas:
        cert = certify_frozen_threshold(cal_scores, cal_wrong, alpha=alpha, delta=0.05)
        ev = evaluate_on_test(test_scores, test_wrong, cert)
        rows.append({"alpha": alpha, "calibration": asdict(cert), "test": asdict(ev)})
    return rows


def main() -> None:
    # 1. Power table (exact zero-error minimum accepted trajectories)
    power_table = {
        str(a): min_accepted_for_zero_errors(a, delta=0.05)
        for a in (0.01, 0.05, 0.10, 0.15, 0.20, 0.30)
    }

    # 2. HotpotQA (100 tasks = 200 traces -> task-level 50/50 cal/test split)
    hp_s1 = Path("results/study1_hotpotqa_100")
    hp_s2 = Path("results/study2_hotpotqa_100")
    hp_traces = load_traces(hp_s1 / "traces.jsonl")
    hp_by_id = {tr.trace_id: tr for tr in hp_traces}
    hp_c1 = _load_preds(hp_s1, "stage2_", hp_by_id, "C1", 4)
    hp_c2 = _load_preds(hp_s1, "stage2_", hp_by_id, "C2", 4)
    hp_c3 = _load_preds(hp_s1, "stage2_", hp_by_id, "C3", 4)
    hp_ver = {
        row["task_id"]: row
        for b in range(10)
        for line in (hp_s2 / f"verify_out_{b}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }

    # Trajectory-level risk score for frozen axiom_full policy (uses post-verify risk when Verify runs)
    w_hp = CostWeights(w_verification=2.0, w_human=10.0, wrong_accept_loss=25.0)
    hp_traj_score = {}
    hp_traj_wrong = {}
    for tr in hp_traces:
        inp = DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=hp_c1[tr.trace_id]["p_wrong"],
            p_wrong_c3=hp_c3[tr.trace_id]["p_wrong"],
            predicted_source_c3=hp_c3[tr.trace_id]["predicted_source"],
            envelope_tokens_c1=50,
            envelope_tokens_c3=270,
        )
        act = choose_initial_action(inp, "axiom_full", w_hp, accept_threshold=0.25)
        if act == "Verify":
            v = hp_ver[tr.task_id]
            hp_traj_score[tr.trace_id] = float(v["post_verify_p_wrong"])
            hp_traj_wrong[tr.trace_id] = int(
                normalize_answer(str(v["verified_answer"])) != normalize_answer(tr.ground_truth)
            )
        elif act == "Accept":
            hp_traj_score[tr.trace_id] = hp_c3[tr.trace_id]["p_wrong"]
            hp_traj_wrong[tr.trace_id] = int(tr.is_wrong)
        else:  # Escalate -> un-acceptable in Track A
            hp_traj_score[tr.trace_id] = 1.0
            hp_traj_wrong[tr.trace_id] = int(tr.is_wrong)

    hp_cal_tasks, hp_test_tasks = _task_level_split([tr.task_id for tr in hp_traces], seed=42, cal_frac=0.5)
    hp_cal_tr = [tr for tr in hp_traces if tr.task_id in hp_cal_tasks]
    hp_test_tr = [tr for tr in hp_traces if tr.task_id in hp_test_tasks]
    hp_alphas = (0.05, 0.10, 0.20, 0.30, 0.40)

    hotpotqa_cert = {
        "C1_confidence": _eval_alphas(
            np.array([hp_c1[tr.trace_id]["p_wrong"] for tr in hp_cal_tr]),
            np.array([int(tr.is_wrong) for tr in hp_cal_tr]),
            np.array([hp_c1[tr.trace_id]["p_wrong"] for tr in hp_test_tr]),
            np.array([int(tr.is_wrong) for tr in hp_test_tr]),
            hp_alphas,
        ),
        "C2_evidence": _eval_alphas(
            np.array([hp_c2[tr.trace_id]["p_wrong"] for tr in hp_cal_tr]),
            np.array([int(tr.is_wrong) for tr in hp_cal_tr]),
            np.array([hp_c2[tr.trace_id]["p_wrong"] for tr in hp_test_tr]),
            np.array([int(tr.is_wrong) for tr in hp_test_tr]),
            hp_alphas,
        ),
        "C3_axiom_envelope": _eval_alphas(
            np.array([hp_c3[tr.trace_id]["p_wrong"] for tr in hp_cal_tr]),
            np.array([int(tr.is_wrong) for tr in hp_cal_tr]),
            np.array([hp_c3[tr.trace_id]["p_wrong"] for tr in hp_test_tr]),
            np.array([int(tr.is_wrong) for tr in hp_test_tr]),
            hp_alphas,
        ),
        "axiom_full_trajectory": _eval_alphas(
            np.array([hp_traj_score[tr.trace_id] for tr in hp_cal_tr]),
            np.array([hp_traj_wrong[tr.trace_id] for tr in hp_cal_tr]),
            np.array([hp_traj_score[tr.trace_id] for tr in hp_test_tr]),
            np.array([hp_traj_wrong[tr.trace_id] for tr in hp_test_tr]),
            hp_alphas,
        ),
    }

    # 3. Distribution-Shift Robustness Tests (NOT covered guarantees!)
    # Shift A: calibrate on clean (none), test on failure-injected
    hp_clean = [tr for tr in hp_traces if tr.injection_mode == "none"]
    hp_inj = [tr for tr in hp_traces if tr.injection_mode != "none"]
    shift_clean_to_inj = _eval_alphas(
        np.array([hp_c3[tr.trace_id]["p_wrong"] for tr in hp_clean]),
        np.array([int(tr.is_wrong) for tr in hp_clean]),
        np.array([hp_c3[tr.trace_id]["p_wrong"] for tr in hp_inj]),
        np.array([int(tr.is_wrong) for tr in hp_inj]),
        (0.20, 0.30, 0.40),
    )

    # Shift B: calibrate on clean + 3 modes, test on unseen corrupt_upstream_claim
    hp_seen = [tr for tr in hp_traces if tr.injection_mode != "corrupt_upstream_claim"]
    hp_unseen = [tr for tr in hp_traces if tr.injection_mode == "corrupt_upstream_claim"]
    shift_unseen_upstream = _eval_alphas(
        np.array([hp_c3[tr.trace_id]["p_wrong"] for tr in hp_seen]),
        np.array([int(tr.is_wrong) for tr in hp_seen]),
        np.array([hp_c3[tr.trace_id]["p_wrong"] for tr in hp_unseen]),
        np.array([int(tr.is_wrong) for tr in hp_unseen]),
        (0.20, 0.30, 0.40),
    )

    # 4. HumanEval+ with Test-Driven Repair (50 tasks = 100 traces -> 25/25 task-level split)
    he_dir = Path("results/humaneval_plus_50")
    he_traces = load_traces(he_dir / "traces.jsonl")
    he_by_id = {tr.trace_id: tr for tr in he_traces}
    he_c1 = _load_preds(he_dir, "he_s2_", he_by_id, "C1", 2)
    he_c3 = _load_preds(he_dir, "he_s2_", he_by_id, "C3", 2)
    he_base = {g["task_id"]: g for g in json.loads((he_dir / "he_base_plus_grades.json").read_text(encoding="utf-8"))}
    he_rep = json.loads((he_dir / "he_repair_grades.json").read_text(encoding="utf-8"))

    he_traj_score = {}
    he_traj_wrong = {}
    for tr in he_traces:
        inp = DelegationInput(
            trace_id=tr.trace_id,
            sender_confidence=tr.hop_b.confidence.value,
            p_wrong_c1=he_c1[tr.trace_id]["p_wrong"],
            p_wrong_c3=he_c3[tr.trace_id]["p_wrong"],
            predicted_source_c3=he_c3[tr.trace_id]["predicted_source"],
            envelope_tokens_c1=180,
            envelope_tokens_c3=310,
        )
        act = choose_initial_action(inp, "axiom_full", w_hp, accept_threshold=0.25)
        if act == "Verify":
            if tr.trace_id in he_rep:
                rg = he_rep[tr.trace_id]
                he_traj_score[tr.trace_id] = 0.05 if rg["base_passed"] else 0.95
                he_traj_wrong[tr.trace_id] = int(not bool(rg["plus_passed"]))
            else:
                b_ok = bool(he_base[tr.task_id]["base_passed"]) if tr.injection_mode == "none" else True
                he_traj_score[tr.trace_id] = 0.05 if b_ok else 0.95
                he_traj_wrong[tr.trace_id] = int(tr.is_wrong)
        elif act == "Accept":
            he_traj_score[tr.trace_id] = he_c3[tr.trace_id]["p_wrong"]
            he_traj_wrong[tr.trace_id] = int(tr.is_wrong)
        else:
            he_traj_score[tr.trace_id] = 1.0
            he_traj_wrong[tr.trace_id] = int(tr.is_wrong)

    # Note: 50/50 split gives 50 cal traces (max power to certify ~alpha=0.06+); report alpha in {0.05, 0.10, 0.15, 0.25}
    he_cal_tasks, he_test_tasks = _task_level_split([tr.task_id for tr in he_traces], seed=42, cal_frac=0.5)
    he_cal_tr = [tr for tr in he_traces if tr.task_id in he_cal_tasks]
    he_test_tr = [tr for tr in he_traces if tr.task_id in he_test_tasks]
    he_alphas = (0.05, 0.10, 0.15, 0.25)

    humaneval_cert = {
        "C1_confidence": _eval_alphas(
            np.array([he_c1[tr.trace_id]["p_wrong"] for tr in he_cal_tr]),
            np.array([int(tr.is_wrong) for tr in he_cal_tr]),
            np.array([he_c1[tr.trace_id]["p_wrong"] for tr in he_test_tr]),
            np.array([int(tr.is_wrong) for tr in he_test_tr]),
            he_alphas,
        ),
        "axiom_full_with_repair": _eval_alphas(
            np.array([he_traj_score[tr.trace_id] for tr in he_cal_tr]),
            np.array([he_traj_wrong[tr.trace_id] for tr in he_cal_tr]),
            np.array([he_traj_score[tr.trace_id] for tr in he_test_tr]),
            np.array([int(he_traj_wrong[tr.trace_id]) for tr in he_test_tr]),
            he_alphas,
        ),
    }

    out_dir = Path("results/study3")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "zero_error_min_accepted_delta_0_05": power_table,
        "hotpotqa_50_50_task_split": {
            "cal_tasks": len(hp_cal_tasks),
            "test_tasks": len(hp_test_tasks),
            "cal_traces": len(hp_cal_tr),
            "test_traces": len(hp_test_tr),
            "methods": hotpotqa_cert,
        },
        "hotpotqa_distribution_shift": {
            "clean_to_injected": shift_clean_to_inj,
            "unseen_corrupt_upstream": shift_unseen_upstream,
        },
        "humaneval_plus_50_50_task_split": {
            "cal_tasks": len(he_cal_tasks),
            "test_tasks": len(he_test_tasks),
            "cal_traces": len(he_cal_tr),
            "test_traces": len(he_test_tr),
            "methods": humaneval_cert,
        },
    }
    (out_dir / "study3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Zero-Error Min Accepted (delta=0.05) ===")
    print(json.dumps(power_table))
    print("\n=== HotpotQA (50/50 task split) ===")
    for name, rows in hotpotqa_cert.items():
        print(f"  [{name}]")
        for r in rows:
            c, t = r["calibration"], r["test"]
            print(f"    alpha={r['alpha']:.2f} | cert={str(c['certified']):5s} | thr={str(c['selected_threshold']):>4s} | cal_ucb={c['cal_ucb']:.3f} cal_cov={c['cal_coverage']:.3f} | test_risk={t['test_observed_risk']:.3f} test_cov={t['test_coverage']:.3f} ok={t['within_alpha']}")
    print("\n=== HotpotQA Distribution Shift (C3) ===")
    for label, rows in [("clean->injected", shift_clean_to_inj), ("unseen_upstream", shift_unseen_upstream)]:
        print(f"  [{label}]")
        for r in rows:
            c, t = r["calibration"], r["test"]
            print(f"    alpha={r['alpha']:.2f} | cert={str(c['certified']):5s} | thr={str(c['selected_threshold']):>4s} | test_risk={t['test_observed_risk']:.3f} test_cov={t['test_coverage']:.3f} ok={t['within_alpha']}")
    print("\n=== HumanEval+ with Repair (25/25 task split) ===")
    for name, rows in humaneval_cert.items():
        print(f"  [{name}]")
        for r in rows:
            c, t = r["calibration"], r["test"]
            print(f"    alpha={r['alpha']:.2f} | cert={str(c['certified']):5s} | thr={str(c['selected_threshold']):>4s} | cal_ucb={c['cal_ucb']:.3f} cal_cov={c['cal_coverage']:.3f} | test_risk={t['test_observed_risk']:.3f} test_cov={t['test_coverage']:.3f} ok={t['within_alpha']}")


if __name__ == "__main__":
    main()
