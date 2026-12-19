"""Evaluate Codex V9 (results/study5/v9_codex_out.jsonl) against all Study 5 verifiers (EM & Token-F1)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from axiom.pipeline import load_traces, normalize_answer
from experiments.eval_hotpotqa_token_f1 import token_f1


def _phi(a: list[int], b: list[int]) -> float:
    tp = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    tn = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    fp = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    fn = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d > 0 else 0.0


def _lmap(paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["task_id"]] = row
    return out


def main() -> None:
    s5 = Path("results/study5")
    ids = set(json.loads((s5 / "stratified_50_ids.json").read_text(encoding="utf-8")))
    traces = [
        t
        for t in load_traces(Path("results/study1_hotpotqa_100/traces.jsonl"))
        if t.injection_mode == "none" and t.task_id in ids
    ]
    assert len(traces) == 50
    v9 = _lmap([s5 / "v9_codex_out.jsonl"])
    assert set(v9.keys()) == ids, f"Mismatch: {len(v9)} vs {len(ids)}"

    regimes = [
        ("V1_self_flash", _lmap([s5 / "v1_self_out_b0.jsonl", s5 / "v1_self_out_b1.jsonl"]), True),
        ("V2_blind_flash", _lmap([Path(f"results/study2_hotpotqa_100/verify_out_{b}.jsonl") for b in range(10)]), False),
        ("V3_blind_pro", _lmap([s5 / "v3_pro_out_b0.jsonl", s5 / "v3_pro_out_b1.jsonl"]), False),
        ("V4_blind_flash_lite", _lmap([s5 / "v4_lite_out_b0.jsonl", s5 / "v4_lite_out_b1.jsonl"]), False),
        ("V6_gpt_oss_120b", _lmap([s5 / "v6_gpt_oss_120b_out.jsonl"]), False),
        ("V7_qwen3_8_27b", _lmap([s5 / "v7_qwen3_8_27b_out.jsonl"]), False),
        ("V9_codex_gpt_tera_5_6", v9, False),
    ]

    out_rows = []
    for name, vm, ua in regimes:
        ae, ve, pn, pw, fa, fx, awn = [], [], 0, 0, 0, 0, 0
        f1_vals, ae_f1, ve_f1, pn_f1, pw_f1, fx_f1, awn_f1 = [], [], [], 0, 0, 0, 0
        for tr in traces:
            v = vm[tr.task_id]
            aw = int(tr.is_wrong)
            va = str(v["verified_answer"])
            vw = int(normalize_answer(va) != normalize_answer(tr.ground_truth))
            pr = float(v.get("post_verify_p_wrong", 0.5))
            passed = bool(v["approved_agent_b"]) if (ua and "approved_agent_b" in v) else (pr <= 0.25)
            ow = aw if (ua and "approved_agent_b" in v) else vw
            ae.append(aw)
            ve.append(vw)
            if aw:
                awn += 1
                if passed:
                    fa += 1
                if not vw:
                    fx += 1
            if passed:
                pn += 1
                if ow:
                    pw += 1

            f1 = token_f1(va, tr.ground_truth)
            f1_vals.append(f1)
            awf = int(token_f1(tr.predicted_answer, tr.ground_truth) < 0.5)
            vwf = int(f1 < 0.5)
            owf = awf if (ua and "approved_agent_b" in v) else vwf
            ae_f1.append(awf)
            ve_f1.append(vwf)
            if awf:
                awn_f1 += 1
                if not vwf:
                    fx_f1 += 1
            if passed:
                pn_f1 += 1
                if owf:
                    pw_f1 += 1

        out_rows.append(
            {
                "condition": name,
                "pass_rate": round(pn / 50, 4),
                "em_err": round(sum(ve) / 50, 4),
                "em_R_v": round(pw / pn if pn else 0.0, 4),
                "em_false_appr": round(fa / awn if awn else 0.0, 4),
                "em_fixed": fx,
                "em_total_err": awn,
                "em_phi": round(_phi(ae, ve), 4),
                "mean_token_f1": round(sum(f1_vals) / 50, 4),
                "f1_err": round(sum(ve_f1) / 50, 4),
                "f1_R_v": round(pw_f1 / pn_f1 if pn_f1 else 0.0, 4),
                "f1_fixed": fx_f1,
                "f1_total_err": awn_f1,
                "f1_phi": round(_phi(ae_f1, ve_f1), 4),
            }
        )

    (s5 / "study5_v9_codex_summary.json").write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    print("=== Study 5 Stratified 50 HotpotQA: EXACT MATCH ===")
    for r in out_rows:
        print(
            f"  {r['condition']:22s} | pass={r['pass_rate']:.2f} | EM_err={r['em_err']:.2f} "
            f"| R_v={r['em_R_v']:.3f} | FA={r['em_false_appr']:.3f} | fix={r['em_fixed']:2d}/{r['em_total_err']} | phi={r['em_phi']:+.3f}"
        )
    print("\n=== Study 5 Stratified 50 HotpotQA: OFFICIAL TOKEN-F1 (<0.5) ===")
    for r in out_rows:
        print(
            f"  {r['condition']:22s} | mean_F1={r['mean_token_f1']:.3f} | F1_err={r['f1_err']:.2f} "
            f"| R_v={r['f1_R_v']:.3f} | fix={r['f1_fixed']:2d}/{r['f1_total_err']} | phi={r['f1_phi']:+.3f}"
        )


if __name__ == "__main__":
    main()
