"""CLI runner for AXIOM Milestone 1 (Study 1: C0-C3 Provenance & Dependency Replay)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from axiom.benchmarks import (
    TaskItem,
    load_hotpotqa_pilot,
    load_humaneval_plus,
    make_synthetic_hotpotqa_tasks,
)
from axiom.llm_client import LLMClient, MockStudy1Client, OpenAICompatibleClient
from axiom.metrics import compute_condition_metrics, paired_bootstrap_delta
from axiom.pipeline import FrozenTrace, InjectionMode, inject_failure, run_two_hop_task, save_traces
from axiom.receiver import ReceiverPrediction, score_trace_condition
from axiom.schema import Condition

CONDITIONS: tuple[Condition, ...] = ("C0", "C1", "C2", "C3")
INJECTION_MODES: tuple[InjectionMode, ...] = (
    "drop_evidence",
    "corrupt_evidence",
    "corrupt_upstream_claim",
    "flawed_reasoning",
)


def run_study1(
    tasks: list[TaskItem],
    agent_a: LLMClient,
    agent_b: LLMClient,
    receiver: LLMClient,
    out_dir: Path,
    model_a: str = "mock-a",
    model_b: str = "mock-b",
) -> dict:
    """Execute Stage 1 (capture + failure injection) and Stage 2 (C0-C3 replay)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    traces: list[FrozenTrace] = []
    for idx, task in enumerate(tasks):
        clean_trace = run_two_hop_task(task, agent_a, agent_b, model_a=model_a, model_b=model_b)
        traces.append(clean_trace)
        mode = INJECTION_MODES[idx % len(INJECTION_MODES)]
        traces.append(inject_failure(clean_trace, mode))

    save_traces(traces, out_dir / "traces.jsonl")

    preds_by_cond: dict[Condition, list[ReceiverPrediction]] = {c: [] for c in CONDITIONS}
    for cond in CONDITIONS:
        for trace in traces:
            preds_by_cond[cond].append(score_trace_condition(trace, cond, receiver))

    c0_metrics = compute_condition_metrics(preds_by_cond["C0"])
    summary_rows = []
    for cond in CONDITIONS:
        m = compute_condition_metrics(preds_by_cond[cond], c0_mean_tokens=c0_metrics.mean_envelope_tokens)
        summary_rows.append(
            {
                "condition": m.condition,
                "n": m.n,
                "error_rate": round(m.error_rate, 4),
                "auroc": round(m.auroc, 4),
                "auprc": round(m.auprc, 4),
                "brier": round(m.brier, 4),
                "ece": round(m.ece, 4),
                "mean_envelope_tokens": round(m.mean_envelope_tokens, 1),
                "overhead_pct_vs_c0": round(m.overhead_pct_vs_c0, 1),
            }
        )

    y_true = np.array([1 if p.is_wrong else 0 for p in preds_by_cond["C3"]], dtype=int)
    s_c3 = np.array([p.p_wrong for p in preds_by_cond["C3"]], dtype=float)
    s_c1 = np.array([p.p_wrong for p in preds_by_cond["C1"]], dtype=float)
    s_c2 = np.array([p.p_wrong for p in preds_by_cond["C2"]], dtype=float)

    d_c3_c1 = paired_bootstrap_delta(y_true, s_c3, s_c1, metric_fn=roc_auc_score)
    d_c3_c2 = paired_bootstrap_delta(y_true, s_c3, s_c2, metric_fn=roc_auc_score)

    report = {
        "conditions": summary_rows,
        "auroc_delta_c3_vs_c1": {
            "mean": round(d_c3_c1[0], 4),
            "ci95": [round(d_c3_c1[1], 4), round(d_c3_c1[2], 4)],
            "p_one_sided": round(d_c3_c1[3], 4),
        },
        "auroc_delta_c3_vs_c2": {
            "mean": round(d_c3_c2[0], 4),
            "ci95": [round(d_c3_c2[1], 4), round(d_c3_c2[2], 4)],
            "p_one_sided": round(d_c3_c2[3], 4),
        },
    }
    (out_dir / "study1_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AXIOM Study 1 (C0-C3 replay)")
    parser.add_argument("--benchmark", choices=["hotpotqa", "humaneval_plus"], default="hotpotqa")
    parser.add_argument("--n-tasks", type=int, default=100)
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic MockStudy1Client")
    parser.add_argument("--model-a", default="gpt-4o-mini")
    parser.add_argument("--model-b", default="gpt-4o-mini")
    parser.add_argument("--model-receiver", default="gpt-4o-mini")
    parser.add_argument("--out-dir", type=Path, default=Path("results/study1_hotpotqa"))
    args = parser.parse_args()

    if args.mock and args.data_file is None and args.benchmark == "hotpotqa":
        tasks = make_synthetic_hotpotqa_tasks(args.n_tasks)
    elif args.benchmark == "hotpotqa":
        tasks = load_hotpotqa_pilot(n=args.n_tasks, jsonl_path=args.data_file)
    else:
        tasks = load_humaneval_plus(n=args.n_tasks, jsonl_path=args.data_file)

    if args.mock:
        client: LLMClient = MockStudy1Client()
        agent_a, agent_b, receiver = client, client, client
    else:
        agent_a = OpenAICompatibleClient(model=args.model_a)
        agent_b = OpenAICompatibleClient(model=args.model_b)
        receiver = OpenAICompatibleClient(model=args.model_receiver)

    report = run_study1(
        tasks=tasks,
        agent_a=agent_a,
        agent_b=agent_b,
        receiver=receiver,
        out_dir=args.out_dir,
        model_a=args.model_a,
        model_b=args.model_b,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
