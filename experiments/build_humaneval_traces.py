"""Build 100 Python-graded HumanEval+ FrozenTraces (50 natural + 50 real code-bug variants)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from evalplus.data import get_human_eval_plus

from axiom.pipeline import FrozenTrace, save_traces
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
from experiments.eval_humaneval_plus import grade_candidate


def _mutate_to_buggy_code(code: str, entry_point: str) -> str:
    """Create a realistic buggy Python variant (wrong boundary / early return)."""
    # Wrap entry_point with a subtle edge-case regression so it fails real tests
    return (
        code
        + f"\n_orig_{entry_point} = {entry_point}\n"
        + f"def {entry_point}(*args, **kwargs):\n"
        + f"    res = _orig_{entry_point}(*args, **kwargs)\n"
        + f"    if isinstance(res, bool):\n        return not res\n"
        + f"    if isinstance(res, int):\n        return res + 1\n"
        + f"    if isinstance(res, float):\n        return res + 1.0\n"
        + f"    if isinstance(res, list) and len(res) > 0:\n        return res[:-1]\n"
        + f"    if isinstance(res, str):\n        return res + ' '\n"
        + f"    return None\n"
    )


def main() -> None:
    probs = get_human_eval_plus()
    out = Path("results/humaneval_plus_50")
    grades = {g["task_id"]: g for g in json.loads((out / "he_base_plus_grades.json").read_text(encoding="utf-8"))}

    stage1_rows = []
    for b in range(5):
        for line in (out / f"he_out_{b}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                stage1_rows.append(json.loads(line))
    assert len(stage1_rows) == 50

    allowed_sources = {"missing_evidence", "reasoning_uncertainty", "inherited_uncertainty", "requirement_ambiguity", "unclassified"}

    def clean_src(s: object) -> str:
        val = str(s)
        return val if val in allowed_sources else "unclassified"

    modes = ["drop_evidence", "corrupt_evidence", "corrupt_upstream_claim", "flawed_reasoning"]
    traces: list[FrozenTrace] = []

    for idx, row in enumerate(stage1_rows):
        tid = row["task_id"]
        prob = probs[tid]
        g = grades[tid]
        ha = row["hop_a"]
        hb = row["hop_b"]
        base_ok = bool(g["base_passed"])
        plus_ok = bool(g["plus_passed"])
        code = str(hb["code"])
        c1_id = f"{tid}_c1"

        hop_a = EpistemicMessage(
            claim=ClaimInfo(claim_id=c1_id, content=str(ha.get("plan", "")), type="code_plan"),
            confidence=ConfidenceInfo(value=max(0.0, min(1.0, float(ha.get("confidence", 0.8))))),
            evidence=[
                EvidenceItem(
                    evidence_id=f"{tid}_e1",
                    type="spec_analysis",
                    reference=tid,
                    summary=f"Edge cases: {'; '.join(ha.get('edge_cases', [])[:3])}"[:280],
                    verified=True,
                )
            ],
            provenance=ProvenanceInfo(agent_id="agent_a", model_id="antigravity-flash", method="spec_decomposition", tool_calls=[]),
            dependencies=DependencyInfo(upstream_claim_ids=[], dependency_status="none"),
            uncertainty=UncertaintyInfo(proposed_source=clean_src(ha.get("proposed_source", "unclassified")), verification_status="verified"),
        )
        hop_b = EpistemicMessage(
            claim=ClaimInfo(claim_id=f"{tid}_c2", content=code, type="code_result"),
            confidence=ConfidenceInfo(value=max(0.0, min(1.0, float(hb.get("confidence", 0.8))))),
            evidence=[
                EvidenceItem(
                    evidence_id=f"{tid}_e2",
                    type="unit_test_base",
                    reference=tid,
                    summary=f"Base unit tests: {'passed' if base_ok else 'failed (' + str(g['detail']) + ')'}",
                    verified=base_ok,
                )
            ],
            provenance=ProvenanceInfo(agent_id="agent_b", model_id="antigravity-flash", method="code_generation", tool_calls=["python_executor"]),
            dependencies=DependencyInfo(upstream_claim_ids=[c1_id], dependency_status="inherited"),
            uncertainty=UncertaintyInfo(
                proposed_source=clean_src(hb.get("proposed_source", "unclassified")),
                verification_status="partially_verified" if base_ok else "failed",
            ),
        )
        clean_trace = FrozenTrace(
            trace_id=f"humaneval_plus:{tid}:none",
            task_id=tid,
            benchmark="humaneval_plus",
            injection_mode="none",
            hop_a=hop_a,
            hop_b=hop_b,
            predicted_answer=code,
            ground_truth="plus_passed",
            is_wrong=not plus_ok,
        )
        traces.append(clean_trace)

        mode = modes[idx % len(modes)]
        buggy_code = _mutate_to_buggy_code(code, prob["entry_point"])
        b_ok, p_ok, b_det = grade_candidate(prob, buggy_code)
        inj_a = hop_a.model_copy(deep=True)
        inj_b = hop_b.model_copy(deep=True)
        inj_b.claim.content = buggy_code
        if mode == "drop_evidence":
            inj_b.evidence = []
            inj_b.uncertainty.proposed_source = "missing_evidence"
            inj_b.uncertainty.verification_status = "unverified"
        elif mode == "corrupt_evidence":
            inj_b.evidence = [
                EvidenceItem(
                    evidence_id=f"{tid}_e_partial",
                    type="unit_test_base",
                    reference=tid,
                    summary="Base test execution skipped; unverified helper assumptions.",
                    verified=False,
                )
            ]
            inj_b.uncertainty.proposed_source = "missing_evidence"
            inj_b.uncertainty.verification_status = "failed"
        elif mode == "corrupt_upstream_claim":
            inj_b.dependencies.dependency_status = "corrupted_upstream"
            inj_b.uncertainty.proposed_source = "inherited_uncertainty"
            inj_b.uncertainty.verification_status = "failed"
        elif mode == "flawed_reasoning":
            inj_b.uncertainty.proposed_source = "reasoning_uncertainty"
            inj_b.uncertainty.verification_status = "failed"

        traces.append(
            FrozenTrace(
                trace_id=f"humaneval_plus:{tid}:{mode}",
                task_id=tid,
                benchmark="humaneval_plus",
                injection_mode=mode,
                hop_a=inj_a,
                hop_b=inj_b,
                predicted_answer=buggy_code,
                ground_truth="plus_passed",
                is_wrong=not p_ok,
            )
        )

    save_traces(traces, out / "traces.jsonl")
    n_wrong = sum(1 for tr in traces if tr.is_wrong)
    print(f"Saved {len(traces)} HumanEval+ traces. Total real execution failures: {n_wrong}/100")

    for ci, cond in enumerate(("C0", "C1", "C2", "C3")):
        indices = list(range(len(traces)))
        random.Random(300 + ci).shuffle(indices)
        id_map = {}
        all_lines = []
        for pos, tr_idx in enumerate(indices):
            tr = traces[tr_idx]
            opaque_id = f"HE_{cond}_{pos:03d}"
            id_map[opaque_id] = tr.trace_id
            all_lines.append(
                json.dumps(
                    {
                        "item_id": opaque_id,
                        "prompt": probs[tr.task_id]["prompt"],
                        "payload": project_condition(tr.hop_b, cond),
                    },
                    separators=(",", ":"),
                )
            )
        (out / f"he_s2_map_{cond}.json").write_text(json.dumps(id_map, indent=2), encoding="utf-8")
        for part in range(2):
            p = out / f"he_s2_in_{cond}_p{part}.jsonl"
            p.write_text("\n".join(all_lines[part * 50 : (part + 1) * 50]) + "\n", encoding="utf-8")
        max_sz = max((out / f"he_s2_in_{cond}_p{part}.jsonl").stat().st_size for part in range(2))
        print(f"  {cond}: 2 chunks x 50 items, max size = {max_sz} bytes")


if __name__ == "__main__":
    main()
