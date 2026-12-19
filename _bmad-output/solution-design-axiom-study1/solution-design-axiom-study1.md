---
title: "Solution Design: AXIOM Milestone 1 (Study 1 Provenance & Dependency Replay Prototype)"
template: solution-design
version: 1.0.0
status: final
created: "2026-12-14"
updated: "2026-12-14"
sources:
  - "../../AXIOM_Detailed_Research_Proposal.md"
  - "../research-axiom-literature/research-axiom-literature.md"
---

# Solution Design: AXIOM Milestone 1 (Study 1 Provenance & Dependency Replay Prototype)

## Table of Contents

- [Executive summary](#executive-summary)
- [Problem and constraints](#problem-and-constraints)
- [Options considered](#options-considered)
- [Proposed solution](#proposed-solution)
- [Integration and data flows](#integration-and-data-flows)
- [Operational and security posture](#operational-and-security-posture)
- [Rollout and risks](#rollout-and-risks)
- [Cost and effort](#cost-and-effort)
- [Open questions](#open-questions)

## Executive summary

Milestone 1 of AXIOM tests a single falsifiable question before investing in full 3-action delegation or trajectory-level conformal risk control: **given identical underlying agent outputs, does providing evidence provenance and upstream claim dependencies (`C3`) improve downstream error prediction over calibrated scalar confidence (`C1`) and confidence + evidence (`C2`)?**

We recommend a **two-stage decoupled replay architecture** in plain Python (`uv`, Pydantic v2, JSONL traces, `scikit-learn`/`scipy`):
1. **Stage 1 (Trace Capture & Controlled Failure Injection):** Execute a 2-hop pipeline (`Agent A: Retriever/Generator` → `Agent B: Reasoner`) once per task on a **100-task HotpotQA pilot** (with automatic fallback/extension to **`HumanEval+`** for deterministic code-execution ground truth), serializing raw claims, evidence, and ground-truth labels to `traces.jsonl`.
2. **Stage 2 (Deterministic Condition Replay `C0`–`C3`):** Project the exact same frozen traces into four conditions (`C0` claim only, `C1` + confidence, `C2` + evidence, `C3` full 6-field epistemic contract) and score downstream error probability $\hat{r}_c = P(\text{Wrong} \mid x_c)$ via the Receiver.

We chose plain Python + JSONL replay over **LangGraph + live multi-condition runs** and **single-pass live generation**, accepting the trade-off of writing a small custom trace projector in exchange for zero generation-variance confounders and exact per-condition token accounting. Go/no-go sign-off rests on Study 1 showing statistically significant AUROC/AUPRC/Brier improvement for `C3` over `C1`/`C2` at manageable token overhead.

## Problem and constraints

Multi-agent systems fail silently when downstream agents inherit unverified upstream claims. Per [AXIOM_Detailed_Research_Proposal.md](../../AXIOM_Detailed_Research_Proposal.md), Study 1 must isolate the predictive value of the 6-field Epistemic Message Contract without confounding it with LLM generation variance, delegation branching, or conformal calibration.

| ID | Constraint / Target | Bound / Requirement |
|---|---|---|
| **INV-1** | Confounder-free comparison | `C0`–`C3` **must** evaluate identical underlying agent outputs and failure injections per task. |
| **INV-2** | Claim-level granularity | Dependencies track `claim_id` edges (`upstream_claim_ids`), not coarse agent-level edges. |
| **INV-3** | Primary pilot scope | 100-task `HotpotQA` pilot first; `HumanEval+` wired as automatic secondary benchmark when needed. |
| **INV-4** | No premature machinery | Defer `Accept`/`Verify`/`Escalate` loops, conformal risk control, and `PropUQ-MAS` (`B5`) until Study 1 passes. |
| **OKR-1** | Primary discrimination | `C3` improves AUROC & AUPRC for downstream error prediction over `C1` (paired bootstrap $p < 0.05$). `[ASSUMPTION: target effect size >= +0.03 AUROC]` |
| **OKR-2** | Communication overhead | Median `C3` envelope token overhead measured explicitly; target `< 10%` of transmitted message tokens (empirical check, not a hard build blocker). |

## Options considered

| Option | Strengths | Costs & Risks | INV / OKR Fit |
|---|---|---|---|
| **Status Quo: Live separate runs per condition (`C0`–`C3`)** | Zero replay code needed; tests end-to-end live behavior. | LLM stochasticity changes underlying answers across `C0`–`C3`, confounding communication format with generation quality; 4× generation API cost. | Fails **INV-1**. |
| **Option A: LangGraph + SQLite orchestrator** | Built-in state graph, persistence, and conditional routing ready for Studies 2–3. | Framework boilerplate slows Milestone 1; harder to enforce strict byte/token-level projection parity across `C0`–`C3`. | Passes **INV-1**, over-engineered for **INV-4**. |
| **Option B (Chosen): Plain Python 2-Stage Replay + Pydantic v2 + JSONL** | Guarantees **INV-1** via frozen trace projection; zero framework overhead; exact token counting; trivially unit-tested offline. | Requires thin custom trace serializer; conditional branching in Study 2 will later need a small loop or LangGraph migration. | Best fit for **INV-1–INV-4** and **OKR-1–OKR-2**. |

## Proposed solution

Milestone 1 is organized as a lean `uv`-managed Python package (`src/axiom/`) with four focused modules:

1. **`schema.py` (Pydantic v2 Epistemic Contract & Projector):**
   * Defines `EpistemicMessage` with compact fields (`claim`, `confidence`, `evidence`, `provenance`, `dependencies`, `uncertainty`).
   * Implements `project_condition(msg, condition: Literal["C0", "C1", "C2", "C3"]) -> dict` so every condition serializes deterministically from the same `EpistemicMessage` instance.
2. **`pipeline.py` (Stage 1 Trace Generator & Failure Injector):**
   * Runs `Agent A` (evidence retrieval/synthesis on `HotpotQA` or code generation on `HumanEval+`) → `Agent B` (multi-hop reasoning / test-claim synthesis) once per task.
   * Applies deterministic failure injections (`drop_evidence`, `corrupt_evidence`, `corrupt_upstream_claim`, `flawed_reasoning`) to produce controlled negative cases alongside natural failures, writing `FrozenTrace` records to `traces.jsonl`.
3. **`receiver.py` (Stage 2 Receiver Assessor):**
   * Accepts projected payloads (`C0`–`C3`), calls a structured-output LLM or deterministic/mock scorer in offline tests, and returns `(p_wrong: float, predicted_source: str, prompt_tokens: int)`.
4. **`metrics.py` (Statistical & Overhead Evaluator):**
   * Computes AUROC, AUPRC, Brier score, ECE, paired bootstrap 95% confidence intervals (`C3` vs. `C1`/`C2`), and token overhead `(% delta vs. C0)`.

```mermaid
flowchart LR
    T["Task (HotpotQA / HumanEval+)"] --> S1["Stage 1: 2-Hop Pipeline (A -> B)"]
    S1 --> INJ["Failure Injector (Clean + Corrupted)"]
    INJ --> JL["Frozen Traces (traces.jsonl)"]
    JL --> PRJ["Condition Projector (C0 | C1 | C2 | C3)"]
    PRJ --> RCV["Stage 2: Receiver Risk Scorer"]
    RCV --> MET["Metrics: AUROC, AUPRC, Brier, Token Overhead"]
```

## Integration and data flows

Stage 1 and Stage 2 are strictly separated by the `FrozenTrace` JSONL boundary so `C0`–`C3` can be re-run, audited, or re-scored without re-generating agent trajectories.

```mermaid
sequenceDiagram
    participant Runner as run_study1.py
    participant Pipe as Stage 1 (A -> B)
    participant Store as traces.jsonl
    participant Proj as Condition Projector
    participant Recv as Stage 2 Receiver

    Runner->>Pipe: Run task (HotpotQA / HumanEval+)
    Pipe-->>Store: Write FrozenTrace + ground_truth_wrong
    loop For condition in [C0, C1, C2, C3]
        Runner->>Proj: project_condition(trace, condition)
        Proj-->>Runner: Compact JSON payload
        Runner->>Recv: score_claim(payload)
        Recv-->>Runner: p_wrong, prompt_tokens
    end
    Runner->>Runner: Compute paired bootstrap & token delta
```

* **Idempotency & Replay:** Each `FrozenTrace` carries a deterministic `trace_id = f"{benchmark}:{task_id}:{injection_mode}"`. Stage 2 skips already-scored `(trace_id, condition)` pairs when resuming.
* **Benchmark Adapter Boundary:** `HotpotQA` (primary, 100-task pilot) and `HumanEval+` (secondary deterministic code benchmark) implement a single `TaskItem(task_id, benchmark, question, context, ground_truth)` interface so switching or combining benchmarks requires zero changes to `schema.py`, `receiver.py`, or `metrics.py`.

## Operational and security posture

* **Deterministic vs. Probabilistic Boundaries:**
  * **Deterministic:** `EpistemicMessage` schema validation, `C0`–`C3` projection, failure-injection mutations, ground-truth exact-match/unit-test grading, token counting, and metric computation.
  * **Probabilistic:** `Agent A`/`Agent B` generation (Stage 1) and `Receiver` error-probability estimation (Stage 2).
* **Offline / Non-AI Fallback:** A deterministic `MockLLMClient` is built into the harness so the entire Stage 1 → Injection → `C0`–`C3` Replay → Metrics pipeline runs end-to-end in `pytest` without API keys or network calls.
* **Prompt-Injection & Secret Hygiene:** External benchmark contexts (`HotpotQA` Wikipedia passages) are wrapped as untrusted data fields inside `evidence.items` rather than system instructions. API keys are read exclusively from environment variables (`OPENAI_API_KEY` / `GEMINI_API_KEY`) and never logged to `traces.jsonl`.

## Rollout and risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| `C3` fails to beat `C2` (`evidence` alone captures the signal) | Medium | High | Report honestly per Milestone 1 gate; simplify the 6-field contract before building Study 2. |
| JSON envelope exceeds 10% token overhead on short QA claims | High | Medium | Use compact IDs (`c1`, `e1`) and `exclude_none=True`; measure overhead empirically across `C0`–`C3`. |
| Synthetic failure injections dominate natural LLM errors | Medium | Medium | Tag `injection_mode="none"` separately from injected traces and report AUROC on both slices. |

**Sign-off Owners:**

| Approver | Area | Status |
|---|---|---|
| Research Lead (User) | Milestone 1 scope & `HotpotQA` → `HumanEval+` priority | Approved |
| Winston (Architect) | Two-stage replay design & minimal Python stack | Approved |

## Cost and effort

* **Build effort:** ~1–2 days for scaffolding, unit-tested offline replay, and `HotpotQA` / `HumanEval+` adapters.
* **API spend (`100` HotpotQA tasks × `2` hops + `4` replay conditions):** `[ASSUMPTION: ~600–800 short LLM calls total for the 100-task pilot including 1–2 injection variants per task; ~$2–$10 depending on model tier]`. Hard `max_tasks` and `budget_usd` CLI flags will cap spend during pilot runs.

## Open questions

1. **Model pair for Stage 1 & Stage 2:** Which specific LLM APIs/models (e.g., GPT-4o-mini / Gemini Flash / local open-weight model) should be configured as `Agent A`, `Agent B`, and `Receiver` for the first live 100-task `HotpotQA` run? *(Owner: Research Lead; needed before live run, not blocking offline code & tests.)*
