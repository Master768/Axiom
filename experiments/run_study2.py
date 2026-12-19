"""CLI runner for Study 2 (Three-Action Delegation Policy vs. Baselines, Track A)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from axiom.cost_model import CostWeights
from axiom.pipeline import FrozenTrace, load_traces
from axiom.policy import DelegationInput, PolicyName
from axiom.study2_eval import TrajectoryOutcome, evaluate_policy_track_a

POLICIES: tuple[PolicyName, ...] = (
    "fixed_confidence",
    "calibrated_confidence",
    "verifier_first",
    "axiom_no_source",
    "axiom_full",
)


def run_study2_from_artifacts(
    traces_path: Path,
    c1_preds: dict[str, dict],
    c3_preds: dict[str, dict],
    verify_outcomes: dict[str, TrajectoryOutcome],
    out_dir: Path,
    accept_threshold: float = 0.25,
    weights: CostWeights | None = None,
) -> dict:
    """Evaluate all 5 Study 2 policies on frozen traces + Stage 2 C1/C3 + verifier outcomes."""
    traces = load_traces(traces_path)
    w = weights or CostWeights()
    inputs: list[DelegationInput] = []
    for tr in traces:
        p1 = c1_preds[tr.trace_id]
        p3 = c3_preds[tr.trace_id]
        inputs.append(
            DelegationInput(
                trace_id=tr.trace_id,
                sender_confidence=tr.hop_b.confidence.value,
                p_wrong_c1=float(p1["p_wrong"]),
                p_wrong_c3=float(p3["p_wrong"]),
                predicted_source_c3=str(p3["predicted_source"]),
                envelope_tokens_c1=int(p1.get("envelope_tokens", 50)),
                envelope_tokens_c3=int(p3.get("envelope_tokens", 270)),
            )
        )

    rows = [
        asdict(
            evaluate_policy_track_a(
                inputs=inputs,
                outcomes=verify_outcomes,
                policy=pol,
                weights=w,
                accept_threshold=accept_threshold,
            )
        )
        for pol in POLICIES
    ]

    # Sensitivity sweep across alternative cost ratios (human=5x vs 10x vs 20x verify)
    sensitivity = {}
    for label, hw in [("low_human_5", 5.0), ("base_human_10", 10.0), ("high_human_20", 20.0)]:
        sw = CostWeights(w_inference=w.w_inference, w_verification=w.w_verification, w_human=hw, wrong_accept_loss=w.wrong_accept_loss)
        sensitivity[label] = [
            asdict(evaluate_policy_track_a(inputs, verify_outcomes, pol, sw, accept_threshold=accept_threshold))
            for pol in POLICIES
        ]

    report = {
        "n_trajectories": len(inputs),
        "accept_threshold": accept_threshold,
        "weights": asdict(w),
        "policies": rows,
        "cost_sensitivity": sensitivity,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "study2_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _build_mock_study2_data(n: int = 40) -> tuple[list[DelegationInput], dict[str, TrajectoryOutcome]]:
    """Create deterministic offline Study 2 inputs covering clean, resolvable, and ambiguous cases."""
    inputs: list[DelegationInput] = []
    outcomes: dict[str, TrajectoryOutcome] = {}
    sources = ["unclassified", "missing_evidence", "inherited_uncertainty", "reasoning_uncertainty", "requirement_ambiguity"]
    for i in range(n):
        src = sources[i % len(sources)]
        tid = f"mock:{i:03d}:{src}"
        is_clean = src == "unclassified"
        is_ambig = src == "requirement_ambiguity"
        p3 = 0.08 if is_clean else (0.72 if is_ambig else 0.65)
        p1 = 0.12  # Uninformative scalar confidence
        inputs.append(
            DelegationInput(
                trace_id=tid,
                sender_confidence=0.88,
                p_wrong_c1=p1,
                p_wrong_c3=p3,
                predicted_source_c3=src,
                envelope_tokens_c1=50,
                envelope_tokens_c3=270,
            )
        )
        # Automated Verify fixes resolvable errors (missing/inherited/reasoning), NOT ambiguity
        post_wrong = False if (is_clean or not is_ambig) else True
        post_p = 0.06 if not post_wrong else 0.78
        outcomes[tid] = TrajectoryOutcome(
            trace_id=tid,
            initial_is_wrong=not is_clean,
            post_verify_is_wrong=post_wrong,
            post_verify_p_wrong=post_p,
        )
    return inputs, outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AXIOM Study 2 delegation policy evaluation")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("results/study2_mock"))
    parser.add_argument("--accept-threshold", type=float, default=0.25)
    args = parser.parse_args()

    if args.mock:
        inputs, outcomes = _build_mock_study2_data(50)
        w = CostWeights()
        rows = [
            asdict(evaluate_policy_track_a(inputs, outcomes, pol, w, accept_threshold=args.accept_threshold))
            for pol in POLICIES
        ]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        report = {"n_trajectories": len(inputs), "policies": rows}
        (args.out_dir / "study2_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    else:
        raise SystemExit("Pass --mock or call run_study2_from_artifacts() with Study 1 + verifier files.")


if __name__ == "__main__":
    main()
