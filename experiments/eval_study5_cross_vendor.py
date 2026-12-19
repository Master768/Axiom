"""Compare 3 genuinely distinct model vendors (Google, OpenAI gpt-oss, Alibaba Qwen) on stratified 50 HotpotQA tasks."""

from __future__ import annotations

import json
import math
from pathlib import Path

from axiom.pipeline import load_traces, normalize_answer


def _phi_corr(a: list[int], b: list[int]) -> float:
    n = len(a)
    tp = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    tn = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    fp = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    fn = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denom if denom > 0 else 0.0


def _load_map(paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["task_id"]] = row
    return out


def _eval(name: str, vendor: str, traces: list, vmap: dict[str, dict], use_approved: bool = False) -> dict:
    a_err: list[int] = []
    v_err: list[int] = []
    passed_n = 0
    passed_wrong = 0
    a_wrong_n = 0
    false_appr = 0
    fixed = 0
    both_wrong = 0
    for tr in traces:
        v = vmap[tr.task_id]
        aw = int(tr.is_wrong)
        vw = int(normalize_answer(str(v["verified_answer"])) != normalize_answer(tr.ground_truth))
        pw = float(v.get("post_verify_p_wrong", 0.5))
        if use_approved and "approved_agent_b" in v:
            passed = bool(v["approved_agent_b"])
            outcome_wrong = aw
        else:
            passed = pw <= 0.25
            outcome_wrong = vw
        a_err.append(aw)
        v_err.append(vw)
        if aw:
            a_wrong_n += 1
            if passed:
                false_appr += 1
            if vw:
                both_wrong += 1
            else:
                fixed += 1
        if passed:
            passed_n += 1
            if outcome_wrong:
                passed_wrong += 1
    return {
        "condition": name,
        "vendor_family": vendor,
        "n_tasks": len(traces),
        "agent_b_error_rate": round(a_wrong_n / len(traces), 4),
        "verifier_error_rate": round(sum(v_err) / len(traces), 4),
        "pass_rate": round(passed_n / len(traces), 4),
        "R_v_wrong_given_pass": round(passed_wrong / passed_n if passed_n else 0.0, 4),
        "false_approval_rate": round(false_appr / a_wrong_n if a_wrong_n else 0.0, 4),
        "errors_fixed": fixed,
        "both_wrong": both_wrong,
        "phi_corr": round(_phi_corr(a_err, v_err), 4),
    }


def main() -> None:
    s5 = Path("results/study5")
    ids = set(json.loads((s5 / "stratified_50_ids.json").read_text(encoding="utf-8")))
    traces = [
        tr
        for tr in load_traces(Path("results/study1_hotpotqa_100/traces.jsonl"))
        if tr.injection_mode == "none" and tr.task_id in ids
    ]
    assert len(traces) == 50

    rows = [
        _eval("V1_self_flash", "Google (same, anchored)", traces, _load_map([s5 / "v1_self_out_b0.jsonl", s5 / "v1_self_out_b1.jsonl"]), use_approved=True),
        _eval("V2_blind_flash", "Google (same, blind)", traces, _load_map([Path(f"results/study2_hotpotqa_100/verify_out_{b}.jsonl") for b in range(10)])),
        _eval("V3_blind_pro", "Google (stronger tier)", traces, _load_map([s5 / "v3_pro_out_b0.jsonl", s5 / "v3_pro_out_b1.jsonl"])),
        _eval("V4_blind_flash_lite", "Google (lighter tier)", traces, _load_map([s5 / "v4_lite_out_b0.jsonl", s5 / "v4_lite_out_b1.jsonl"])),
        _eval("V6_blind_gpt_oss_120b", "OpenAI open-weights (Groq)", traces, _load_map([s5 / "v6_gpt_oss_120b_out.jsonl"])),
        _eval("V7_blind_qwen3_8_27b", "Alibaba Qwen (Groq)", traces, _load_map([s5 / "v7_qwen3_8_27b_out.jsonl"])),
    ]

    # Inter-vendor ensemble: majority / agreement check between Google pro + OpenAI gpt-oss-120b + Qwen 3.8 27B
    v3m = _load_map([s5 / "v3_pro_out_b0.jsonl", s5 / "v3_pro_out_b1.jsonl"])
    v6m = _load_map([s5 / "v6_gpt_oss_120b_out.jsonl"])
    v7m = _load_map([s5 / "v7_qwen3_8_27b_out.jsonl"])
    ens_pass = 0
    ens_wrong = 0
    ens_false_appr = 0
    a_wrong_n = sum(1 for tr in traces if tr.is_wrong)
    for tr in traces:
        a3 = normalize_answer(str(v3m[tr.task_id]["verified_answer"]))
        a6 = normalize_answer(str(v6m[tr.task_id]["verified_answer"]))
        a7 = normalize_answer(str(v7m[tr.task_id]["verified_answer"]))
        # Strict 2-of-3 cross-vendor consensus agreement
        if a3 == a6:
            agreed_ans, passed = a3, True
        elif a3 == a7:
            agreed_ans, passed = a3, True
        elif a6 == a7:
            agreed_ans, passed = a6, True
        else:
            agreed_ans, passed = "", False
        if passed:
            ens_pass += 1
            if agreed_ans != normalize_answer(tr.ground_truth):
                ens_wrong += 1
            if tr.is_wrong:
                ens_false_appr += 1

    ensemble = {
        "condition": "V8_cross_vendor_2of3_consensus",
        "members": ["V3_blind_pro", "V6_blind_gpt_oss_120b", "V7_blind_qwen3_8_27b"],
        "n_tasks": 50,
        "pass_rate": round(ens_pass / 50, 4),
        "R_v_wrong_given_pass": round(ens_wrong / ens_pass if ens_pass else 0.0, 4),
        "false_approval_rate": round(ens_false_appr / a_wrong_n if a_wrong_n else 0.0, 4),
    }

    summary = {"stratified_50_cross_vendor": rows, "consensus_ensemble": ensemble}
    (s5 / "study5_cross_vendor_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Study 5 Cross-Vendor Comparison (Stratified 50 Natural HotpotQA: 28 errors + 22 correct) ===")
    for r in rows:
        print(
            f"  {r['condition']:23s} | pass={r['pass_rate']:.2f} | R_v={r['R_v_wrong_given_pass']:.3f} "
            f"| false_appr={r['false_approval_rate']:.3f} | ver_err={r['verifier_error_rate']:.2f} "
            f"| fixed={r['errors_fixed']:2d}/28 both_wrong={r['both_wrong']:2d} | phi={r['phi_corr']:+.3f}"
        )
    print(f"\n  {ensemble['condition']:30s} | pass={ensemble['pass_rate']:.2f} | R_v={ensemble['R_v_wrong_given_pass']:.3f} | false_appr={ensemble['false_approval_rate']:.3f}")


if __name__ == "__main__":
    main()
