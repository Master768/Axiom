"""Study 5: Verifier independence, R_v = P(Wrong | Verification Passed), and error correlation."""

from __future__ import annotations

import json
import math
from pathlib import Path

from axiom.pipeline import load_traces, normalize_answer


def _phi_corr(a: list[int], b: list[int]) -> float:
    """Matthews / Pearson phi correlation between two binary error vectors."""
    n = len(a)
    if n == 0:
        return 0.0
    tp = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    tn = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    fp = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    fn = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denom if denom > 0 else 0.0


def _load_jsonl_map(paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["task_id"]] = row
    return out


def _eval_hotpotqa_verifier(
    name: str,
    model_overlap: str,
    traces: list,
    ver_map: dict[str, dict],
    accept_thr: float = 0.25,
    use_approved_flag: bool = False,
) -> dict:
    agent_err: list[int] = []
    ver_err: list[int] = []
    passed_n = 0
    passed_wrong_n = 0
    agent_wrong_n = 0
    agent_wrong_approved_n = 0
    both_wrong_n = 0
    fixed_n = 0

    for tr in traces:
        v = ver_map[tr.task_id]
        a_wrong = int(tr.is_wrong)
        v_ans = str(v["verified_answer"])
        v_wrong = int(normalize_answer(v_ans) != normalize_answer(tr.ground_truth))
        p_wrong = float(v.get("post_verify_p_wrong", 0.5))
        if use_approved_flag and "approved_agent_b" in v:
            passed = bool(v["approved_agent_b"])
            outcome_wrong = a_wrong
        else:
            passed = p_wrong <= accept_thr
            outcome_wrong = v_wrong

        agent_err.append(a_wrong)
        ver_err.append(v_wrong)
        if a_wrong:
            agent_wrong_n += 1
            if passed:
                agent_wrong_approved_n += 1
            if v_wrong:
                both_wrong_n += 1
            else:
                fixed_n += 1
        if passed:
            passed_n += 1
            if outcome_wrong:
                passed_wrong_n += 1

    r_v = (passed_wrong_n / passed_n) if passed_n > 0 else 0.0
    false_approval = (agent_wrong_approved_n / agent_wrong_n) if agent_wrong_n > 0 else 0.0
    return {
        "condition": name,
        "model_overlap": model_overlap,
        "n_tasks": len(traces),
        "agent_b_error_rate": round(agent_wrong_n / len(traces), 4),
        "verifier_error_rate": round(sum(ver_err) / len(traces), 4),
        "verification_pass_rate": round(passed_n / len(traces), 4),
        "R_v_wrong_given_pass": round(r_v, 4),
        "false_approval_rate_of_agent_errors": round(false_approval, 4),
        "errors_fixed_by_verifier": fixed_n,
        "correlated_both_wrong": both_wrong_n,
        "phi_error_correlation": round(_phi_corr(agent_err, ver_err), 4),
    }


def main() -> None:
    hp_traces = [
        tr for tr in load_traces(Path("results/study1_hotpotqa_100/traces.jsonl")) if tr.injection_mode == "none"
    ]
    s5_dir = Path("results/study5")

    v1_map = _load_jsonl_map([s5_dir / "v1_self_out_b0.jsonl", s5_dir / "v1_self_out_b1.jsonl"])
    v2_map = _load_jsonl_map([Path(f"results/study2_hotpotqa_100/verify_out_{b}.jsonl") for b in range(10)])
    v3_map = _load_jsonl_map([s5_dir / "v3_pro_out_b0.jsonl", s5_dir / "v3_pro_out_b1.jsonl"])
    v4_map = _load_jsonl_map([s5_dir / "v4_lite_out_b0.jsonl", s5_dir / "v4_lite_out_b1.jsonl"])

    hp_results = [
        _eval_hotpotqa_verifier(
            "V1_self_verify_flash",
            "same_model_anchored",
            hp_traces,
            v1_map,
            use_approved_flag=True,
        ),
        _eval_hotpotqa_verifier(
            "V2_indep_flash",
            "same_family_separate_instance",
            hp_traces,
            v2_map,
        ),
        _eval_hotpotqa_verifier(
            "V3_indep_pro",
            "different_tier_stronger",
            hp_traces,
            v3_map,
        ),
        _eval_hotpotqa_verifier(
            "V4_indep_flash_lite",
            "different_tier_lighter",
            hp_traces,
            v4_map,
        ),
    ]

    # Deterministic HumanEval+ verifier (base_input pass vs hidden plus_input truth)
    he_grades = json.loads(Path("results/humaneval_plus_50/he_base_plus_grades.json").read_text(encoding="utf-8"))
    he_passed = sum(1 for g in he_grades if g["base_passed"])
    he_passed_wrong = sum(1 for g in he_grades if g["base_passed"] and not g["plus_passed"])
    he_agent_wrong = sum(1 for g in he_grades if not g["plus_passed"])
    he_det = {
        "condition": "V5_deterministic_base_tests_HE_natural",
        "model_overlap": "none_deterministic_python",
        "n_tasks": len(he_grades),
        "agent_b_error_rate": round(he_agent_wrong / len(he_grades), 4),
        "verifier_error_rate": round(he_passed_wrong / len(he_grades), 4),
        "verification_pass_rate": round(he_passed / len(he_grades), 4),
        "R_v_wrong_given_pass": round(he_passed_wrong / he_passed if he_passed else 0.0, 4),
        "false_approval_rate_of_agent_errors": round(he_passed_wrong / he_agent_wrong if he_agent_wrong else 0.0, 4),
        "phi_error_correlation": None,
    }

    summary = {"hotpotqa_natural_100": hp_results, "humaneval_deterministic_natural_50": he_det}
    (s5_dir / "study5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Study 5: Verifier Independence on 100 Natural HotpotQA Tasks ===")
    for r in hp_results:
        print(
            f"  {r['condition']:24s} | pass={r['verification_pass_rate']:.2f} | R_v={r['R_v_wrong_given_pass']:.3f} "
            f"| false_appr={r['false_approval_rate_of_agent_errors']:.3f} | ver_err={r['verifier_error_rate']:.2f} "
            f"| fixed={r['errors_fixed_by_verifier']:2d} both_wrong={r['correlated_both_wrong']:2d} | phi={r['phi_error_correlation']:+.3f}"
        )
    print("\n=== Study 5: Deterministic Verifier on 50 Natural HumanEval+ Tasks ===")
    print(
        f"  {he_det['condition']:38s} | pass={he_det['verification_pass_rate']:.2f} | R_v={he_det['R_v_wrong_given_pass']:.3f} "
        f"| false_appr={he_det['false_approval_rate_of_agent_errors']:.3f}"
    )


if __name__ == "__main__":
    main()
