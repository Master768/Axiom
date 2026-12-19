"""Re-score HotpotQA Studies 1, 2, and 5 using official normalized Token-F1 alongside Exact Match."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from sklearn.metrics import roc_auc_score

from axiom.pipeline import load_traces, normalize_answer


def token_f1(prediction: str, ground_truth: str) -> float:
    """Official HotpotQA normalized token-level F1 score."""
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return 2.0 * prec * rec / (prec + rec)


def _phi_corr(a: list[int], b: list[int]) -> float:
    tp = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    tn = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    fp = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    fn = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denom if denom > 0 else 0.0


def _load_preds(out_dir: Path, prefix: str, cond: str, parts: int) -> dict[str, dict]:
    id_map = json.loads((out_dir / f"{prefix}map_{cond}.json").read_text(encoding="utf-8"))
    preds: dict[str, dict] = {}
    for p in range(parts):
        for line in (out_dir / f"{prefix}out_{cond}_p{p}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                preds[id_map[row["item_id"]]] = {
                    "p_wrong": max(0.0, min(1.0, float(row["p_wrong"]))),
                }
    return preds


def _load_map(paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["task_id"]] = row
    return out


def main() -> None:
    hp_s1 = Path("results/study1_hotpotqa_100")
    traces = load_traces(hp_s1 / "traces.jsonl")
    nat = [tr for tr in traces if tr.injection_mode == "none"]

    # 1. Inspect how many natural EM "errors" are actually partial-span matches (Token-F1 >= 0.5)
    em_wrong_nat = [tr for tr in nat if tr.is_wrong]
    recovered_examples = []
    f1_wrong_nat = 0
    for tr in nat:
        f1 = token_f1(tr.predicted_answer, tr.ground_truth)
        if f1 < 0.5:
            f1_wrong_nat += 1
        elif tr.is_wrong:
            recovered_examples.append(
                {
                    "task_id": tr.task_id,
                    "pred": tr.predicted_answer,
                    "gold": tr.ground_truth,
                    "token_f1": round(f1, 4),
                }
            )

    # 2. Study 1 AUROC under EM vs Token-F1 < 0.5 (note: injected traces retain is_wrong=True)
    y_em = [int(tr.is_wrong) for tr in traces]
    y_f1 = [int(tr.injection_mode != "none" or token_f1(tr.predicted_answer, tr.ground_truth) < 0.5) for tr in traces]
    s1_table = {}
    for cond in ("C0", "C1", "C2", "C3"):
        pm = _load_preds(hp_s1, "stage2_", cond, 4)
        scores = [pm[tr.trace_id]["p_wrong"] for tr in traces]
        s1_table[cond] = {
            "auroc_em": round(float(roc_auc_score(y_em, scores)), 4),
            "auroc_f1_0_5": round(float(roc_auc_score(y_f1, scores)), 4),
        }

    # 3. Study 5 Cross-Vendor comparison (all 50 stratified tasks) under EM vs Token-F1 < 0.5
    s5 = Path("results/study5")
    ids = set(json.loads((s5 / "stratified_50_ids.json").read_text(encoding="utf-8")))
    sub50 = [tr for tr in nat if tr.task_id in ids]
    regimes = [
        ("V1_self_flash", _load_map([s5 / "v1_self_out_b0.jsonl", s5 / "v1_self_out_b1.jsonl"]), True),
        ("V2_blind_flash", _load_map([Path(f"results/study2_hotpotqa_100/verify_out_{b}.jsonl") for b in range(10)]), False),
        ("V3_blind_pro", _load_map([s5 / "v3_pro_out_b0.jsonl", s5 / "v3_pro_out_b1.jsonl"]), False),
        ("V4_blind_flash_lite", _load_map([s5 / "v4_lite_out_b0.jsonl", s5 / "v4_lite_out_b1.jsonl"]), False),
        ("V6_blind_gpt_oss_120b", _load_map([s5 / "v6_gpt_oss_120b_out.jsonl"]), False),
        ("V7_blind_qwen3_8_27b", _load_map([s5 / "v7_qwen3_8_27b_out.jsonl"]), False),
    ]
    s5_f1 = []
    for name, vmap, use_appr in regimes:
        a_err_f1, v_err_f1, f1_scores = [], [], []
        passed_n, passed_wrong_f1, fixed_f1, a_wrong_f1_n = 0, 0, 0, 0
        for tr in sub50:
            v = vmap[tr.task_id]
            aw_f1 = int(token_f1(tr.predicted_answer, tr.ground_truth) < 0.5)
            v_ans = str(v["verified_answer"])
            vf1 = token_f1(v_ans, tr.ground_truth)
            vw_f1 = int(vf1 < 0.5)
            f1_scores.append(vf1)
            passed = bool(v["approved_agent_b"]) if (use_appr and "approved_agent_b" in v) else (float(v.get("post_verify_p_wrong", 0.5)) <= 0.25)
            outcome_wrong = aw_f1 if (use_appr and "approved_agent_b" in v) else vw_f1
            a_err_f1.append(aw_f1)
            v_err_f1.append(vw_f1)
            if aw_f1:
                a_wrong_f1_n += 1
                if not vw_f1:
                    fixed_f1 += 1
            if passed:
                passed_n += 1
                if outcome_wrong:
                    passed_wrong_f1 += 1
        s5_f1.append(
            {
                "condition": name,
                "mean_token_f1": round(sum(f1_scores) / len(f1_scores), 4),
                "verifier_err_f1_0_5": round(sum(v_err_f1) / len(v_err_f1), 4),
                "R_v_f1_0_5": round(passed_wrong_f1 / passed_n if passed_n else 0.0, 4),
                "fixed_f1": f"{fixed_f1}/{a_wrong_f1_n}",
                "phi_f1_0_5": round(_phi_corr(a_err_f1, v_err_f1), 4),
            }
        )

    out_dir = Path("results/hotpotqa_token_f1")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "natural_100": {
            "em_errors": len(em_wrong_nat),
            "f1_0_5_errors": f1_wrong_nat,
            "partial_span_recovered_count": len(recovered_examples),
            "mean_agent_b_token_f1": round(sum(token_f1(tr.predicted_answer, tr.ground_truth) for tr in nat) / len(nat), 4),
            "recovered_examples": recovered_examples,
        },
        "study1_auroc_em_vs_f1": s1_table,
        "study5_cross_vendor_50_f1": s5_f1,
    }
    (out_dir / "token_f1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== Natural 100 HotpotQA: EM errors={len(em_wrong_nat)} -> Token-F1(<0.5) errors={f1_wrong_nat} (recovered {len(recovered_examples)} partial spans) ===")
    print(f"    Mean Agent B Token-F1: {summary['natural_100']['mean_agent_b_token_f1']:.4f}")
    for ex in recovered_examples[:8]:
        print(f"      '{ex['pred']}' vs '{ex['gold']}' -> F1={ex['token_f1']}")
    print("\n=== Study 1 AUROC (EM vs Token-F1<0.5) ===")
    for c, v in s1_table.items():
        print(f"  {c}: EM={v['auroc_em']:.4f} | F1<0.5={v['auroc_f1_0_5']:.4f}")
    print("\n=== Study 5 Cross-Vendor (50 Stratified, Token-F1<0.5) ===")
    for r in s5_f1:
        print(
            f"  {r['condition']:23s} | mean_F1={r['mean_token_f1']:.3f} | err_F1={r['verifier_err_f1_0_5']:.2f} "
            f"| R_v_F1={r['R_v_f1_0_5']:.3f} | fixed={r['fixed_f1']:5s} | phi_F1={r['phi_f1_0_5']:+.3f}"
        )


if __name__ == "__main__":
    main()
