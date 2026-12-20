"""Bucket 3 zero-cost upgrades: #14 shift detector, #18-19 joint utility metric, #22 local latency."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from axiom.cost_model import CostWeights
from axiom.pipeline import load_traces
from axiom.policy import DelegationInput, choose_initial_action
from axiom.risk_control import certify_frozen_threshold
from axiom.shift_detector import check_distribution_shift


def _load_c3_preds() -> dict[str, float]:
    hp_s1 = Path("results/study1_hotpotqa_100")
    id_map = json.loads((hp_s1 / "stage2_map_C3.json").read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for p in range(4):
        for line in (hp_s1 / f"stage2_out_C3_p{p}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[id_map[row["item_id"]]] = max(0.0, min(1.0, float(row["p_wrong"])))
    return out


def main() -> None:
    hp_traces = load_traces(Path("results/study1_hotpotqa_100/traces.jsonl"))
    c3 = _load_c3_preds()

    # 1. #14 Runtime Distribution-Shift Detector Evaluation
    unique = sorted({tr.task_id for tr in hp_traces})
    rng = random.Random(42)
    rng.shuffle(unique)
    cal_ids = set(unique[:50])

    in_dist_cal = np.array([c3[tr.trace_id] for tr in hp_traces if tr.task_id in cal_ids])
    in_dist_test = np.array([c3[tr.trace_id] for tr in hp_traces if tr.task_id not in cal_ids])
    clean = np.array([c3[tr.trace_id] for tr in hp_traces if tr.injection_mode == "none"])
    inj = np.array([c3[tr.trace_id] for tr in hp_traces if tr.injection_mode != "none"])
    seen = np.array([c3[tr.trace_id] for tr in hp_traces if tr.injection_mode != "corrupt_upstream_claim"])
    unseen_up = np.array([c3[tr.trace_id] for tr in hp_traces if tr.injection_mode == "corrupt_upstream_claim"])

    shift_eval = {
        "in_distribution_50_50": asdict(check_distribution_shift(in_dist_cal, in_dist_test)),
        "clean_to_injected": asdict(check_distribution_shift(clean, inj)),
        "seen_to_unseen_corrupt_upstream": asdict(check_distribution_shift(seen, unseen_up)),
    }

    # 2. #18-19 Joint Independence x Accuracy Utility Metric on Study 5 V9 summary
    s5_v9 = json.loads(Path("results/study5/study5_v9_codex_summary.json").read_text(encoding="utf-8"))
    joint_rows = []
    for r in s5_v9:
        # Joint reliability-independence score under Token-F1: higher is better!
        # Combines accuracy when accepted (1 - R_v) with independence (1 - max(0, phi))
        # and effective repair yield = (fixed / total_err) * (1 - R_v)
        f1_eff_repair = (r["f1_fixed"] / r["f1_total_err"]) * (1.0 - r["f1_R_v"]) if r["f1_total_err"] else 0.0
        f1_joint_indep_acc = (1.0 - r["f1_R_v"]) * (1.0 - max(0.0, r["f1_phi"]))
        joint_rows.append(
            {
                "condition": r["condition"],
                "f1_R_v": r["f1_R_v"],
                "f1_phi": r["f1_phi"],
                "f1_effective_repair_score": round(f1_eff_repair, 4),
                "f1_joint_indep_acc": round(f1_joint_indep_acc, 4),
            }
        )
    joint_rows.sort(key=lambda x: x["f1_effective_repair_score"], reverse=True)

    # 3. #22 Local Middleware Overhead Latency (milliseconds, excluding external LLM API latency)
    w = CostWeights(w_verification=2.0, w_human=10.0, wrong_accept_loss=25.0)
    sample_inp = DelegationInput(
        trace_id="bench",
        sender_confidence=0.90,
        p_wrong_c1=0.10,
        p_wrong_c3=0.45,
        predicted_source_c3="inherited_uncertainty",
        envelope_tokens_c1=50,
        envelope_tokens_c3=270,
    )
    n_iter = 2000
    t0 = time.perf_counter()
    for _ in range(n_iter):
        choose_initial_action(sample_inp, "axiom_full", w, accept_threshold=0.25)
    policy_ms_per_item = (time.perf_counter() - t0) * 1000.0 / n_iter

    t0 = time.perf_counter()
    for _ in range(200):
        check_distribution_shift(clean, inj)
    shift_ms_per_batch = (time.perf_counter() - t0) * 1000.0 / 200

    cw_arr = np.array([int(tr.is_wrong) for tr in hp_traces if tr.task_id in cal_ids])
    t0 = time.perf_counter()
    for _ in range(50):
        certify_frozen_threshold(in_dist_cal, cw_arr, alpha=0.40, delta=0.05)
    cert_ms_per_call = (time.perf_counter() - t0) * 1000.0 / 50

    latency = {
        "policy_routing_ms_per_item": round(policy_ms_per_item, 5),
        "shift_detector_ms_per_batch_100": round(shift_ms_per_batch, 3),
        "clopper_pearson_cert_ms_per_call": round(cert_ms_per_call, 3),
        "note": "Local deterministic CPU overhead only; external LLM inference latency dominates end-to-end runtime.",
    }

    out_dir = Path("results/reviewer_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "shift_detector_eval": shift_eval,
        "study5_joint_metrics_f1": joint_rows,
        "local_middleware_latency": latency,
    }
    (out_dir / "bucket3_upgrades_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== 1. #14 Runtime Distribution-Shift Detector (KS alpha=0.01, PSI>=0.25) ===")
    for name, rep in shift_eval.items():
        print(f"  {name:32s} | KS={rep['ks_statistic']:.3f} (p={rep['ks_pvalue']:.2e}) | PSI={rep['psi']:.3f} | HALT={rep['halt_certification']}")
    print("\n=== 2. #18-19 Joint Independence x Accuracy (Study 5, Token-F1) ===")
    for r in joint_rows:
        print(f"  {r['condition']:22s} | R_v={r['f1_R_v']:.3f} phi={r['f1_phi']:+.3f} | eff_repair={r['f1_effective_repair_score']:.3f} | joint_indep_acc={r['f1_joint_indep_acc']:.3f}")
    print("\n=== 3. #22 Local Middleware Latency ===")
    print(f"  Policy routing: {latency['policy_routing_ms_per_item']:.5f} ms/item")
    print(f"  Shift detector (n=100): {latency['shift_detector_ms_per_batch_100']:.3f} ms/batch")
    print(f"  Clopper-Pearson cert: {latency['clopper_pearson_cert_ms_per_call']:.3f} ms/call")


if __name__ == "__main__":
    main()
