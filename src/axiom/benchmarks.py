"""Benchmark adapters for HotpotQA (primary pilot) and HumanEval+ (secondary)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class TaskItem(BaseModel):
    """Unified benchmark task representation for Stage 1 trace generation."""

    task_id: str
    benchmark: Literal["hotpotqa", "humaneval_plus"]
    question: str
    context: list[str] = Field(default_factory=list)
    ground_truth: str


def load_hotpotqa_pilot(n: int = 100, jsonl_path: Path | None = None) -> list[TaskItem]:
    """Load up to `n` HotpotQA tasks from a local JSONL file or HuggingFace `datasets`."""
    if jsonl_path is not None:
        return _load_jsonl_tasks(jsonl_path, "hotpotqa", n)

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` (uv sync --extra benchmarks) or pass --data-file <path.jsonl>."
        ) from exc

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    items: list[TaskItem] = []
    for row in ds.select(range(min(n, len(ds)))):
        titles = row["context"]["title"]
        sentences = row["context"]["sentences"]
        passages = [f"{title}: {' '.join(sents)}" for title, sents in zip(titles, sentences)]
        items.append(
            TaskItem(
                task_id=str(row["id"]),
                benchmark="hotpotqa",
                question=str(row["question"]),
                context=passages,
                ground_truth=str(row["answer"]),
            )
        )
    return items


def load_humaneval_plus(n: int | None = None, jsonl_path: Path | None = None) -> list[TaskItem]:
    """Load HumanEval+ tasks from a local JSONL file or `evalplus`."""
    if jsonl_path is not None:
        return _load_jsonl_tasks(jsonl_path, "humaneval_plus", n)

    try:
        from evalplus.data import get_human_eval_plus  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Install `evalplus` (uv sync --extra benchmarks) or pass --data-file <path.jsonl>."
        ) from exc

    problems = get_human_eval_plus()
    items: list[TaskItem] = []
    for task_id, prob in problems.items():
        items.append(
            TaskItem(
                task_id=str(task_id),
                benchmark="humaneval_plus",
                question=str(prob["prompt"]),
                context=[str(prob.get("entry_point", ""))],
                ground_truth=str(prob.get("canonical_solution", "")),
            )
        )
        if n is not None and len(items) >= n:
            break
    return items


def make_synthetic_hotpotqa_tasks(n: int = 20) -> list[TaskItem]:
    """Generate deterministic HotpotQA-style 2-hop tasks for offline tests and smoke runs."""
    facts = [
        ("Aris", "Solis", "Vespera", "Lumen"),
        ("Kael", "Noria", "Tarsis", "Cinder"),
        ("Mira", "Oakhaven", "Boreal", "Quartz"),
        ("Dorian", "Valen", "Pyre", "Cobalt"),
    ]
    tasks: list[TaskItem] = []
    for i in range(n):
        person, city, region, mineral = facts[i % len(facts)]
        tasks.append(
            TaskItem(
                task_id=f"synth_hp_{i:03d}",
                benchmark="hotpotqa",
                question=f"What mineral is exported by the region containing {person}_{i}'s birthplace?",
                context=[
                    f"Bio {i}: {person}_{i} was born in {city}_{i}, a port town.",
                    f"Geography {i}: {city}_{i} is located in the {region}_{i} region.",
                    f"Trade {i}: The {region}_{i} region primarily exports {mineral}_{i}.",
                ],
                ground_truth=f"{mineral}_{i}",
            )
        )
    return tasks


def _load_jsonl_tasks(
    path: Path,
    benchmark: Literal["hotpotqa", "humaneval_plus"],
    limit: int | None,
) -> list[TaskItem]:
    items: list[TaskItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            items.append(
                TaskItem(
                    task_id=str(raw["task_id"]),
                    benchmark=benchmark,
                    question=str(raw["question"]),
                    context=[str(c) for c in raw.get("context", [])],
                    ground_truth=str(raw["ground_truth"]),
                )
            )
            if limit is not None and len(items) >= limit:
                break
    return items
