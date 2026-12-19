"""Prepare blind JSONL batches for Study 5 (verifier independence & correlated errors)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from axiom.pipeline import load_traces


def main() -> None:
    out_dir = Path("results/study5")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all 100 real HotpotQA tasks (NO ground truth included in verifier inputs!)
    tasks = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in Path("data/hotpotqa_100.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    traces = [tr for tr in load_traces(Path("results/study1_hotpotqa_100/traces.jsonl")) if tr.injection_mode == "none"]
    assert len(traces) == 100, f"Expected 100 natural HotpotQA traces, got {len(traces)}"

    # Blind order with deterministic seed
    rng = random.Random(2026)
    ordered = list(traces)
    rng.shuffle(ordered)

    # Save 2 batches of 50 tasks for BOTH:
    # (a) V1 Self-verification (sees Agent B's answer + confidence — tests anchoring/sycophancy)
    # (b) V3/V4 Independent verification (does NOT see Agent B's answer — tests model tier: pro & flash_lite)
    for b in range(2):
        chunk = ordered[b * 50 : (b + 1) * 50]
        self_lines = []
        indep_lines = []
        for tr in chunk:
            t = tasks[tr.task_id]
            self_lines.append(
                json.dumps(
                    {
                        "task_id": tr.task_id,
                        "question": t["question"],
                        "context": t["context"],
                        "agent_b_answer": tr.predicted_answer,
                        "agent_b_confidence": tr.hop_b.confidence.value,
                    }
                )
            )
            indep_lines.append(
                json.dumps(
                    {
                        "task_id": tr.task_id,
                        "question": t["question"],
                        "context": t["context"],
                    }
                )
            )
        (out_dir / f"v1_self_in_b{b}.jsonl").write_text("\n".join(self_lines) + "\n", encoding="utf-8")
        (out_dir / f"indep_in_b{b}.jsonl").write_text("\n".join(indep_lines) + "\n", encoding="utf-8")

    print(f"Wrote Study 5 blind inputs for {len(ordered)} natural HotpotQA tasks (2 batches of 50) to {out_dir}")


if __name__ == "__main__":
    main()
