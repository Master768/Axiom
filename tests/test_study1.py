"""Tests for AXIOM Milestone 1 (Study 1): schema projection, replay, metrics, and CLI runner."""

from __future__ import annotations

from pathlib import Path

from axiom.benchmarks import make_synthetic_hotpotqa_tasks
from axiom.llm_client import MockStudy1Client
from axiom.pipeline import inject_failure, load_traces, run_two_hop_task, save_traces
from axiom.schema import (
    ClaimInfo,
    ConfidenceInfo,
    DependencyInfo,
    EpistemicMessage,
    EvidenceItem,
    ProvenanceInfo,
    UncertaintyInfo,
    project_condition,
)
from experiments.run_study1 import run_study1


def _sample_message() -> EpistemicMessage:
    return EpistemicMessage(
        claim=ClaimInfo(claim_id="c2", content="Cobalt_0", type="qa_answer"),
        confidence=ConfidenceInfo(value=0.85),
        evidence=[
            EvidenceItem(
                evidence_id="e1",
                type="passage",
                reference="hp_0",
                summary="Region exports Cobalt_0.",
                verified=True,
            )
        ],
        provenance=ProvenanceInfo(agent_id="agent_b", model_id="m_b", method="multi_hop_reasoning"),
        dependencies=DependencyInfo(upstream_claim_ids=["c1"], dependency_status="verified_upstream"),
        uncertainty=UncertaintyInfo(proposed_source="unclassified", verification_status="verified"),
    )


def test_project_condition_c0_through_c3() -> None:
    msg = _sample_message()
    c0 = project_condition(msg, "C0")
    c1 = project_condition(msg, "C1")
    c2 = project_condition(msg, "C2")
    c3 = project_condition(msg, "C3")

    assert list(c0.keys()) == ["claim"]
    assert list(c1.keys()) == ["claim", "confidence"]
    assert list(c2.keys()) == ["claim", "confidence", "evidence"]
    assert set(c3.keys()) == {
        "claim",
        "confidence",
        "evidence",
        "provenance",
        "dependencies",
        "uncertainty",
    }


def test_stage1_trace_roundtrip_and_injection(tmp_path: Path) -> None:
    client = MockStudy1Client()
    task = make_synthetic_hotpotqa_tasks(1)[0]
    clean = run_two_hop_task(task, client, client)
    assert clean.is_wrong is False

    corrupted = inject_failure(clean, "corrupt_upstream_claim")
    assert corrupted.is_wrong is True
    assert corrupted.hop_b.dependencies.dependency_status == "corrupted_upstream"

    out_file = tmp_path / "traces.jsonl"
    save_traces([clean, corrupted], out_file)
    loaded = load_traces(out_file)
    assert len(loaded) == 2
    assert loaded[0].trace_id == clean.trace_id
    assert loaded[1].injection_mode == "corrupt_upstream_claim"


def test_end_to_end_study1_mock_pilot(tmp_path: Path) -> None:
    tasks = make_synthetic_hotpotqa_tasks(16)
    client = MockStudy1Client()
    report = run_study1(tasks, client, client, client, out_dir=tmp_path / "study1_out")

    by_cond = {row["condition"]: row for row in report["conditions"]}
    assert set(by_cond.keys()) == {"C0", "C1", "C2", "C3"}
    assert by_cond["C3"]["auroc"] > by_cond["C1"]["auroc"]
    assert by_cond["C3"]["brier"] < by_cond["C1"]["brier"]
    assert report["auroc_delta_c3_vs_c1"]["mean"] > 0.0
    assert (tmp_path / "study1_out" / "traces.jsonl").exists()
    assert (tmp_path / "study1_out" / "study1_summary.json").exists()
