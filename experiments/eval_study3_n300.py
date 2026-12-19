"""Study 3 scaled to N=300 unique single-trace HotpotQA tasks (zero pairing!) under EM and Token-F1."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from axiom.pipeline import load_traces, normalize_answer
from axiom.risk_control import certify_frozen_threshold, evaluate_on_test, min_accepted_for_zero_errors
from experiments.eval_hotpotqa_token_f1 import token_f1


def main() -> None:
    tasks = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in Path("data/hotpotqa_300.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    # First 100 unique natural tasks (reuse saved Stage 1 + Stage 2 C3 score)
    hp_s1 = Path("results/study1_hotpotqa_100")
    nat100 = [tr for tr in load_traces(hp_s1 / "traces.jsonl") if tr.injection_mode == "none"]
    c3_map = json.loads((hp_s1 / "stage2_map_C3.json").read_text(encoding="utf-8"))
    c3_scores: dict[str, float] = {}
    for p in range(4):
        for line in (hp_s1 / f"stage2_out_C3_p{p}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                c3_scores[c3_map[row["item_id"]]] = max(0.0, min(1.0, float(row["p_wrong"])))

    records: list[dict] = []
    for tr in nat100:
        f1 = token_f1(tr.predicted_answer, tr.ground_truth)
        records.append(
            {
                "task_id": tr.task_id,
                "pred": tr.predicted_answer,
                "gold": tr.ground_truth,
                "p_wrong": c3_scores[tr.trace_id],
                "wrong_em": int(normalize_answer(tr.predicted_answer) != normalize_answer(tr.ground_truth)),
                "wrong_f1": int(f1 < 0.5),
                "token_f1": round(f1, 4),
            }
        )

    # Next 200 unique single-trace tasks from results/study3_n300/new200_out_b{0..3}.jsonl
    n300_dir = Path("results/study3_n300")
    seen = {r["task_id"] for r in records}
    for b in range(4):
        for line in (n300_dir / f"new200_out_b{b}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["task_id"]
            if tid in seen or tid not in tasks:
                continue
            seen.add(tid)
            gold = tasks[tid]["ground_truth"]
            pred = str(row["predicted_answer"])
            f1 = token_f1(pred, gold)
            records.append(
                {
                    "task_id": tid,
                    "pred": pred,
                    "gold": gold,
                    "p_wrong": max(0.0, min(1.0, float(row["p_wrong"]))),
                    "wrong_em": int(normalize_answer(pred) != normalize_answer(gold)),
                    "wrong_f1": int(f1 < 0.5),
                    "token_f1": round(f1, 4),
                }
            )

    assert len(records) == 300, f"Expected 300 unique tasks, got {len(records)}"

    # Deterministic 60/40 unpaired single-trace split (180 cal / 120 test) — enough power for alpha=0.05!
    rng = random.Random(42)
    shuffled = list(records)
    rng.shuffle(shuffled)
    cal = shuffled[:180]
    test = shuffled[180:]

    alphas = (0.05, 0.10, 0.15, 0.20, 0.30)
    grid = sorted({round(float(x), 4) for x in np.linspace(0.0, 1.0, 21)})
    results = {}
    for label, key in (("exact_match", "wrong_em"), ("token_f1_0_5", "wrong_f1")):
        cs = np.array([r["p_wrong"] for r in cal])
        cw = np.array([r[key] for r in cal])
        ts = np.array([r["p_wrong"] for r in test])
        tw = np.array([r[key] for r in test])
        rows = []
        for a in alphas:
            cert = certify_frozen_threshold(cs, cw, alpha=a, candidate_thresholds=grid, delta=0.05)
            ev = evaluate_on_test(ts, tw, cert)
            rows.append({"alpha": a, "calibration": asdict(cert), "test": asdict(ev)})
        results[label] = rows

    summary = {
        "n_total_unique_tasks": len(records),
        "n_cal": len(cal),
        "n_test": len(test),
        "overall_em_error_rate": round(sum(r["wrong_em"] for r in records) / len(records), 4),
        "overall_f1_0_5_error_rate": round(sum(r["wrong_f1"] for r in records) / len(records), 4),
        "overall_mean_token_f1": round(sum(r["token_f1"] for r in records) / len(records), 4),
        "zero_error_min_accepted_delta_0_05": {str(a): min_accepted_for_zero_errors(a, 0.05) for a in alphas},
        "certifications": results,
    }
    (n300_dir / "study3_n300_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"=== Study 3 N=300 Unpaired Single-Trace HotpotQA (cal=180, test=120) ===\n"
        f"    Overall EM err={summary['overall_em_error_rate']:.4f} | "
        f"Token-F1(<0.5) err={summary['overall_f1_0_5_error_rate']:.4f} | "
        f"Mean Token-F1={summary['overall_mean_token_f1']:.4f}"
    )
    for label, rows in results.items():
        print(f"\n  [{label}]")
        for r in rows:
            c, t = r["calibration"], r["test"]
            print(
                f"    alpha={r['alpha']:.2f} | cert={str(c['certified']):5s} | thr={str(c['selected_threshold']):>4s} "
                f"| cal_n={c['cal_n_accepted']:3d} cal_k={c['cal_n_errors']:2d} cal_ucb={c['cal_ucb']:.3f} cal_cov={c['cal_coverage']:.3f} "
                f"| test_risk={t['test_observed_risk']:.3f} test_cov={t['test_coverage']:.3f} ok={t['within_alpha']}"
            )


if __name__ == "__main__":
    main()
