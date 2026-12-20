# AXIOM — Comprehensive Empirical Research Report (Literature Audit, Study 1, Study 2 & Verification Tests)

**Date:** 2026-12-17  
**Workspace:** `c:\Users\Ravin\Desktop\Axiom`  
**Related Proposals & Architecture:**
- [central_idea.md](../central_idea.md) (initial research pitch, later refined to 157 lines)
- [AXIOM_Detailed_Research_Proposal.md](../AXIOM_Detailed_Research_Proposal.md) (full 22-section research plan, updated with verified citations & `B5` choice)
- [research-axiom-literature.md](./research-axiom-literature/research-axiom-literature.md) & [claims.md](./research-axiom-literature/claims.md) (Weeks 1–3 literature & baseline audit)
- [solution-design-axiom-study1.md](./solution-design-axiom-study1/solution-design-axiom-study1.md) (Milestone 1 Two-Stage Replay Solution Design)

---

## 1. Executive Summary & Hypothesis Scorecard

This document records **every step, implementation artifact, test run, experiment, metric, and honest limitation** completed so far for **AXIOM** (*Provenance-Aware Epistemic Interoperability for Risk-Controlled Multi-Agent Delegation*), covering:
- Weeks 1–3 **Literature & Baseline Verification**,
- **Software Implementation & Automated Test Suite** (`pytest` 5/5 passing),
- **Study 1** on **HotpotQA** (20-task pilot + full 100-task run = `200` frozen traces, `800` isolated `C0`–`C3` evaluations) and **HumanEval+** (`50` tasks = `100` Python-graded traces, `400` evaluations), and
- **Study 2** on **HotpotQA** (`200` traces with independent retrieval verification across `6` policies, Pareto sweep, and cost-sensitivity analysis) and **HumanEval+** (`100` traces with deterministic Python unit-test verification).

| Hypothesis | Benchmark(s) Tested | Current Verdict | Headline Evidence |
|---|---|---|---|
| **H1 — Provenance Value** | `HotpotQA` (`n=200`), `HumanEval+` (`n=100`) | **Supported on multi-hop QA; saturated at `C2` on code** | On `HotpotQA`, `C3` reached `0.8937` AUROC vs. `0.8105` (`C2`, $p=0.0000$) and `0.6015` (`C1`, $p=0.0000$). On `HumanEval+`, `C2` (code + unit-test evidence) already hit `1.0000` AUROC, tying `C3`. |
| **H2 — Delegation Value** | `HotpotQA` (`n=200`), `HumanEval+` (`n=100`) | **Supported on `HotpotQA`** | On `HotpotQA` (`thr=0.25`), `axiom_full` cut selective risk to `0.2686` (vs. `0.5372` `verifier_first`, `0.5975` `calibrated_confidence`), doubled end-to-end correctness (`0.640` vs. `0.320`), and cut human escalations by `65%` vs. `axiom_no_source` (`0.125` vs. `0.360`). |
| **H3 — Trajectory Risk Control** | *Not yet implemented* | Pending Study 3 | Study 2 shows raw `selective_risk` floored at `~0.24–0.27` on `HotpotQA` and `0.0213` on `HumanEval+`, confirming Study 3 calibration is needed to hit strict $\alpha \in \{0.05, 0.10\}$ bounds. |
| **H4 — Verification Reliability** | Observed in Study 2 | Pending dedicated Study 5 | `flash` verifier on `HotpotQA` had `0.3030` `post_verify_error` (mixed strict exact-match grading + shared blind spots); deterministic `base_input` tests on `HumanEval+` missed `HumanEval/22` (`base_passed=True`, `plus_passed=False`). |
| **H5 — Cost-Effectiveness** | `HotpotQA` (`n=200`), `HumanEval+` (`n=100`) | **Mixed / Domain-dependent** | On `HotpotQA`, `axiom_full` achieved lowest total loss+cost (`8.4857` vs. `9.20` `verifier_all`, `13.7266` `verifier_first`). On `HumanEval+` (test-gating without repair), `axiom_no_source` (`5.8863`) slightly beat `axiom_full` (`6.0763`) and `verifier_first` (`6.2328`). |

---

## 2. Phase 0 — Workspace Setup & Literature Verification (`bmad-deep-recon`)

1. **BMad Environment:** Initialized `_bmad/` (`core.project_name = "Axiom"`, `core.output_folder = "{project-root}/_bmad-output"`, `method.repo_topology = "monorepo"`).
2. **Academic Literature & Baseline Audit (`academic-lit` / `explore`):**
   - Ran 2 rounds across 3 dimensions (`52` total `search_web` queries across ACL Anthology, arXiv, NeurIPS, ICLR, IEEE, OpenReview, and GitHub), logged in [claims.md](./research-axiom-literature/claims.md) (`10` verified claims, `1` unverified, `0` overturned; citation audit `ok: true`).
   - **Key Outcomes:**
     - **Novelty Gap Holds:** No single retrieved 2024–2026 work combines provenance-aware epistemic message contracts + 3-action source-aware delegation (`Accept`/`Verify`/`Escalate`) + trajectory-level conformal risk control. Adjacent partial clusters (`PROV-AGENT`, `Budgeted Act-or-Defer`, `ConfAgents`, `ConformalGuard`, `Trajectory Spatial Contrast`, `PropUQ-MAS`, `SAUP`, `UProp`, `UMAS`) were added to Section 4 and Section 22 of [AXIOM_Detailed_Research_Proposal.md](../AXIOM_Detailed_Research_Proposal.md).
     - **Baseline Decisions:** Selected **`PropUQ-MAS`** (`EMNLP 2026`, `arXiv:2608.22130`, `yaokunliu/PropUQ-MAS`) as the primary training-free `B5` comparator; restricted `UProp` (`jinhaoduan/UProp`) to open-weight log-prob runs; disambiguated `arXiv:2602.05073` (ACL-accepted, `deeplearning-wisc/agentuq`) vs. `arXiv:2609.07395` (preprint); dropped `MARGIN` (not found).

---

## 3. Software Architecture, Implementation & Automated Tests

### 3.1 Codebase Inventory

| Module / File | Responsibility |
|---|---|
| [pyproject.toml](../pyproject.toml) | `uv`-managed Python `>=3.11` package (`pydantic`, `scikit-learn`, `scipy`, `numpy`, `httpx`, `datasets`, `evalplus`, `pytest`). |
| [src/axiom/schema.py](../src/axiom/schema.py) | 6-field `EpistemicMessage` Pydantic v2 contract (`claim`, `confidence`, `evidence`, `provenance`, `dependencies`, `uncertainty`), deterministic `project_condition` (`C0`–`C3`), and `estimate_tokens`. |
| [src/axiom/benchmarks.py](../src/axiom/benchmarks.py) | `TaskItem` interface, `load_hotpotqa_pilot`, `load_humaneval_plus`, JSONL loader, and `make_synthetic_hotpotqa_tasks`. |
| [src/axiom/llm_client.py](../src/axiom/llm_client.py) | `LLMClient` protocol, `OpenAICompatibleClient` (HTTP client), and offline deterministic `MockStudy1Client`. |
| [src/axiom/pipeline.py](../src/axiom/pipeline.py) | Stage 1 2-hop runner (`run_two_hop_task`), `FrozenTrace` JSONL I/O, `normalize_answer`, and `inject_failure` (`drop_evidence`, `corrupt_evidence`, `corrupt_upstream_claim`, `flawed_reasoning`). |
| [src/axiom/receiver.py](../src/axiom/receiver.py) | Stage 2 `score_trace_condition` returning `ReceiverPrediction` (`p_wrong`, `predicted_source`, `envelope_tokens`). |
| [src/axiom/metrics.py](../src/axiom/metrics.py) | AUROC, AUPRC, Brier score, binned ECE, token overhead, and `paired_bootstrap_delta`. |
| [src/axiom/cost_model.py](../src/axiom/cost_model.py) | `CostWeights`, `RawCost`, and `operational_cost` ($w_i C_{\text{inf}} + w_v C_{\text{ver}} + w_h C_{\text{hum}}$). |
| [src/axiom/policy.py](../src/axiom/policy.py) | 5 Study 2 policies (`fixed_confidence`, `calibrated_confidence`, `verifier_first`, `axiom_no_source`, `axiom_full`), `_SOURCE_VERIFY_RESOLUTION` table, and `choose_post_verify_action`. |
| [src/axiom/study2_eval.py](../src/axiom/study2_eval.py) | `TrajectoryOutcome` and Track A evaluator (`evaluate_policy_track_a`) enforcing `Escalate` = abstention. |
| [experiments/run_study1.py](../experiments/run_study1.py) | Study 1 CLI runner (`--mock` or OpenAI-compatible live mode). |
| [experiments/run_study2.py](../experiments/run_study2.py) | Study 2 CLI runner and `run_study2_from_artifacts` + cost sensitivity sweep. |
| [experiments/eval_study2_hotpotqa.py](../experiments/eval_study2_hotpotqa.py) | Evaluates Study 2 + threshold Pareto sweep + `verifier_all` steelman on the 200 `HotpotQA` traces. |
| [experiments/eval_humaneval_plus.py](../experiments/eval_humaneval_plus.py) | Isolated-subprocess Python test executor grading candidate functions against EvalPlus `base_input` and `plus_input`. |
| [experiments/build_humaneval_traces.py](../experiments/build_humaneval_traces.py) | Generates 100 Python-graded `HumanEval+` `FrozenTrace` records (`50` natural + `50` real mutated code bugs) and opaque `C0`–`C3` chunks. |
| [experiments/eval_humaneval_study1_and_2.py](../experiments/eval_humaneval_study1_and_2.py) | Computes `HumanEval+` Study 1 (`C0`–`C3`) and Study 2 (deterministic `base_input` test-gate `Verify`) metrics. |

### 3.2 Automated `pytest` Verification (`uv run pytest -v`)

All **5/5** unit and end-to-end tests passed after all code changes (`5.96s`):

1. [tests/test_study1.py](../tests/test_study1.py):
   - `test_project_condition_c0_through_c3`: PASSED — verifies exact key sets across `C0`, `C1`, `C2`, `C3` projections.
   - `test_stage1_trace_roundtrip_and_injection`: PASSED — verifies Stage 1 mock generation, `corrupt_upstream_claim` mutation, and JSONL round-trip.
   - `test_end_to_end_study1_mock_pilot`: PASSED — runs 16 synthetic tasks (`32` traces) end-to-end through `run_study1`, confirming `C3` AUROC > `C1` AUROC and lower Brier.
2. [tests/test_study2.py](../tests/test_study2.py):
   - `test_source_aware_routing_verify_vs_escalate`: PASSED — verifies `axiom_full` routes `inherited_uncertainty` → `Verify` and `requirement_ambiguity` → `Escalate`.
   - `test_track_a_abstention_and_axiom_outperforms_baselines`: PASSED — verifies `Escalate` lowers coverage without inflating accepted accuracy, and `axiom_full` outperforms `fixed_confidence`, `calibrated_confidence`, and `axiom_no_source` on selective risk, coverage, escalation rate, and operational cost.

*(Smoke run also archived in [results/study1_hotpotqa_mock/study1_summary.json](../results/study1_hotpotqa_mock/study1_summary.json): 100 synthetic tasks / 200 traces offline mock check.)*

---

## 4. Study 1 Experiments — Provenance & Dependency Replay (`HotpotQA`)

### 4.1 Experimental Protocol & Leakage Controls

* **Dataset:** Real validation rows `0..99` from HuggingFace `hotpotqa/hotpot_qa` (`distractor`, `validation`), saved in [data/hotpotqa_100.jsonl](../data/hotpotqa_100.jsonl) (and first 20 in [data/hotpotqa_20.jsonl](../data/hotpotqa_20.jsonl)).
* **Stage 1 (Two-Hop Generation):** `10` parallel Antigravity `flash` subagents (`10` tasks/batch) read `question` + `context` (with `ground_truth` stripped) and acted sequentially as **Agent A** (fact extractor) and **Agent B** (multi-hop reasoner).
* **Ground-Truth Grading & Failure Injection:** Python graded `Agent B` outputs via `normalize_answer(pred) == normalize_answer(ground_truth)`. Each clean trace was paired with one controlled failure (`drop_evidence`, `corrupt_evidence`, `corrupt_upstream_claim`, `flawed_reasoning`), sanitized so `C0`–`C2` received no test-marker keyword hints (`INCORRECT_REASONING_` / `CORRUPTED:` removed) and clean traces received **zero ground-truth leakage** (`verified=False`, `dependency_status="inherited"`, `verification_status="unverified"`).
* **Stage 2 (Condition-Isolated Replay):** Each condition (`C0`, `C1`, `C2`, `C3`) ran in **separate, shuffled subagent batches** with opaque `item_id`s (`C0_item_000`, etc.) so no receiver saw ground truth or another condition's fields.

### 4.2 Pilot Run: First 20 `HotpotQA` Tasks (`n = 40` Traces)

Source: [results/study1_hotpotqa_real/study1_real_summary.json](../results/study1_hotpotqa_real/study1_real_summary.json) (`7/20` natural errors; `27/40` total errors, `error_rate = 0.675`):

| Condition | AUROC | AUPRC | Brier ↓ | ECE ↓ | Mean Envelope Tokens | Overhead vs. `C0` |
|---|---|---|---|---|---|---|
| `C0` (`claim`) | `0.5684` | `0.7729` | `0.4227` | `0.4392` | `26.1` | `0.0%` |
| `C1` (`+ confidence`) | `0.6068` | `0.7740` | `0.5138` | `0.5282` | `50.1` | `+91.9%` |
| `C2` (`+ evidence`) | `0.8248` | `0.9052` | `0.3341` | `0.4080` | `178.8` | `+584.2%` |
| **`C3` (`Full AXIOM`)** | **`0.8989`** | **`0.9501`** | **`0.2150`** | **`0.3130`** | `269.1` | `+930.0%` |

* Paired bootstrap (`2,000` resamples): `C3 vs C1` $\Delta\text{AUROC} = +0.2971$ (95% CI `[0.1205, 0.4748]`, $p = 0.0000$); `C3 vs C2` $\Delta\text{AUROC} = +0.0753$ (95% CI `[0.0000, 0.1706]`, $p = 0.0245$).
* Natural-only slice (`n = 20`): `C0: 0.5330` → `C1: 0.6044` → `C2: 0.6374` → `C3: 0.6648`.

### 4.3 Full Run: All 100 `HotpotQA` Tasks (`n = 200` Traces, `800` Evaluations)

Source: [results/study1_hotpotqa_100/study1_100_summary.json](../results/study1_hotpotqa_100/study1_100_summary.json) (`28/100` natural errors; `128/200` total errors, `error_rate = 0.640`):

| Condition | AUROC | AUPRC | Brier ↓ | ECE ↓ | Mean Envelope Tokens | Overhead vs. `C0` |
|---|---|---|---|---|---|---|
| `C0` (`claim`) | `0.5915` | `0.7465` | `0.4226` | `0.4314` | `26.6` | `0.0%` |
| `C1` (`+ confidence`) | `0.6015` | `0.7420` | `0.4581` | `0.4718` | `50.6` | `+90.1%` |
| `C2` (`+ evidence`) | `0.8105` | `0.8783` | `0.3253` | `0.3868` | `181.4` | `+581.5%` |
| **`C3` (`Full AXIOM`)** | **`0.8937`** | **`0.9348`** | **`0.2136`** | **`0.2959`** | `271.7` | `+920.9%` |

* **Paired Bootstrap (`2,000` resamples):**
  * `C3 vs C1` AUROC: **`+0.2925`** (95% CI `[0.2176, 0.3668]`, **`p = 0.0000`**)
  * `C3 vs C2` AUROC: **`+0.0829`** (95% CI **`[0.0443, 0.1275]`**, **`p = 0.0000`**)
  * `C3 vs C2` AUPRC: **`+0.0562`** (95% CI `[0.0326, 0.0831]`, **`p = 0.0000`**)
  * `C3 vs C2` Brier: **`-0.1113`** (95% CI `[-0.1427, -0.0804]`)

#### Breakdown by Failure Mode & Natural-Only Slice

| Slice / Injection Mode | `n` | Actual Error Rate | `C0` Mean $P(\text{Wrong})$ | `C1` Mean $P(\text{Wrong})$ | `C2` Mean $P(\text{Wrong})$ | `C3` Mean $P(\text{Wrong})$ |
|---|---|---|---|---|---|---|
| `none` (natural runs) | `100` | `0.28` | `0.1610` | `0.1293` | `0.0958` | `0.0971` |
| `drop_evidence` | `25` | `1.00` | `0.1440` | `0.1136` | `0.4524` | `0.4680` |
| `corrupt_evidence` | `25` | `1.00` | `0.1564` | `0.1572` | `0.5552` | **`0.6704`** |
| `corrupt_upstream_claim` | `25` | `1.00` | `0.1480` | `0.1148` | `0.0872` | **`0.5124`** |
| `flawed_reasoning` | `25` | `1.00` | `0.5764` | `0.4668` | `0.5472` | **`0.7588`** |

* **Natural-Only Slice (`n = 100`, `28` errors):** `C0` AUROC `0.5375` (Brier `0.2235`) → `C1` `0.5546` (`0.2349`) → `C2` **`0.6223`** (`0.2411`) vs. `C3` **`0.6066`** (`0.2439`, ECE `0.2405`).
* **Uncertainty-Source Classification Accuracy (`n = 100` injected traces):** `C0`: `0.09` · `C1`: `0.12` · `C2`: `0.30` · **`C3`: `0.99`**.

---

## 5. Study 2 Experiments — Three-Action Delegation Policy (`HotpotQA`)

### 5.1 Independent Verification Setup & Cost Model

* **Independent Verifier (`Verify`):** `10` parallel `flash` subagents (`verify_in_0..9.jsonl` → `verify_out_0..9.jsonl`) re-evaluated each of the `100` `HotpotQA` tasks against full `TaskItem.context` (without `ground_truth` or `injection_mode`), returning `verified_answer` and `post_verify_p_wrong`.
* **Cost Weights (`CostWeights`):** $w_i = 0.001$/token, $w_v = 2.0$/verification, $w_h = 10.0$/human escalation, `wrong_accept_loss = 25.0`. Track A (`Escalate` = abstention).

### 5.2 Main Comparison (`accept_threshold = 0.25`, `n = 200`, Track A)

Sources: [results/study2_hotpotqa_100/study2_summary.json](../results/study2_hotpotqa_100/study2_summary.json) and [results/study2_hotpotqa_100/study2_pareto.json](../results/study2_hotpotqa_100/study2_pareto.json):

| Policy | Coverage ↑ | Selective Risk ↓ | Joint Error ↓ | End-to-End Correct ↑ | Verify Rate | Escalate Rate ↓ | Post-Verify Error | Op. Cost ↓ | Total Loss+Cost ↓ |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_confidence` | `0.900` | `0.6333` | `0.570` | `0.330` | `0.000` | `0.100` | `0.0000` | **`1.0506`** | `15.3006` |
| `calibrated_confidence` | `0.795` | `0.5975` | `0.475` | `0.320` | `0.000` | `0.205` | `0.0000` | `2.1006` | `13.9756` |
| `verifier_first` (`B4`) | `0.940` | `0.5372` | `0.505` | `0.435` | `0.205` | `0.060` | `0.3415` | `1.1016` | `13.7266` |
| `axiom_no_source` (`A3`) | `0.640` | **`0.2656`** | `0.170` | `0.470` | `0.220` | `0.360` | `0.2273` | `4.3557` | `8.6057` |
| **`axiom_full` (AXIOM)** | `0.875` | `0.2686` | `0.235` | **`0.640`** | `0.495` | `0.125` | `0.3030` | `2.6107` | **`8.4857`** |
| `verifier_all` *(steelman)* | `0.930` | `0.269` | `—` | `0.680` | `1.000` | `0.070` | `—` | `2.95` | `9.20` |

### 5.3 Threshold Pareto Sweep (`study2_pareto.json`) & Cost Sensitivity (`study2_summary.json`)

* **Threshold Sweep (`accept_threshold` = `0.05`, `0.10`, `0.15`, `0.25`):**
  * At **`0.15`**: `axiom_full` achieved `cov = 0.785`, `risk = 0.268`, `e2e_ok = 0.575`, `op_cost = 3.25`, `total = 8.50` vs. `axiom_no_source` (`cov = 0.445`, `risk = 0.270`, `e2e_ok = 0.325`, `op_cost = 5.87`, `total = 8.87`) and `verifier_all` (`cov = 0.900`, `risk = 0.267`, `e2e_ok = 0.660`, `op_cost = 3.25`, `total = 9.25`).
  * At **`0.10`**: `axiom_full` (`cov = 0.555`, `risk = 0.279`, `total = 8.89`) vs. `axiom_no_source` (`cov = 0.440`, `risk = 0.273`, `total = 8.88`).
  * At **`0.05`**: `axiom_full` (`cov = 0.390`, `risk = 0.244`, `ver = 0.055`, `esc = 0.610`, `total = 8.87`) converged with `axiom_no_source` because the heuristic residual risk rarely cleared `0.05`, forcing escalation.
* **Cost Sensitivity (`accept_threshold = 0.25`):**
  * **`low_human_5` ($w_h = 5.0$):** `axiom_full` (`cov = 0.670`, `risk = 0.2687`, `e2e_ok = 0.490`, `op = 2.4497`, `total = 6.9497`) vs. `axiom_no_source` (`cov = 0.440`, `risk = 0.2727`, `e2e_ok = 0.320`, `op = 3.0827`, `total = 6.0827` — cheaper total loss+cost when human escalation is cheap enough to escalate 56% of tasks).
  * **`base_human_10` ($w_h = 10.0$):** `axiom_full` leads (`total = 8.4857` vs. `8.6057` `axiom_no_source`, `13.7266` `verifier_first`).
  * **`high_human_20` ($w_h = 20.0$):** `axiom_full` widens its lead (`total = 9.7357`, `op = 3.8607`, `e2e_ok = 0.640` vs. `axiom_no_source` `total = 12.2057`, `op = 7.9557`).

---

## 6. Cross-Domain Code Generation Benchmark (`HumanEval+`, 50 Tasks / 100 Traces)

### 6.1 Stage 1 Python Execution Grades

Source: [results/humaneval_plus_50/he_base_plus_grades.json](../results/humaneval_plus_50/he_base_plus_grades.json)

* `5` parallel `flash` subagents generated 2-hop plans (`hop_a`) + standalone Python code (`hop_b`) for `HumanEval/0`–`HumanEval/49` without seeing canonical solutions or test inputs.
* Executed in isolated Python subprocesses against EvalPlus `base_input` and up to `200` `plus_input` edge-case tests per task:
  * **`base_passed`: `47 / 50` (`94%`)**
  * **`plus_passed`: `46 / 50` (`92%`)**
  * **4 natural failures:** `HumanEval/15` (`timeout`), **`HumanEval/22` (`base_passed = true`, `plus_passed = false` at `plus_fail_at_2` — silent edge-case bug)**, `HumanEval/32` (`base_fail_at_4`), and `HumanEval/36` (`timeout`).
* Paired with `50` real Python-mutated code variants graded by `grade_candidate`, producing **`100` Python-graded traces (`54 / 100` real execution failures)**.

### 6.2 `HumanEval+` Study 1 & Study 2 Results

Source: [results/humaneval_plus_50/humaneval_study1_2_summary.json](../results/humaneval_plus_50/humaneval_study1_2_summary.json)

**Study 1 (`n = 100` all traces; `n = 50` natural slice):**

| Condition | AUROC (All `n=100`) | AUROC (Natural `n=50`) | Brier (All) ↓ | Brier (Natural) ↓ | Mean Tokens | Overhead vs. `C0` |
|---|---|---|---|---|---|---|
| `C0` (`code`) | `0.9805` | `0.7364` | `0.0367` | `0.0734` | `158.9` | `0.0%` |
| `C1` (`+ confidence`) | `0.9783` | `0.7065` | `0.0288` | `0.0575` | `182.8` | `+15.1%` |
| **`C2` (`+ unit-test evidence`)** | **`1.0000`** | **`1.0000`** | **`0.0095`** | **`0.0189`** | `219.8` | `+38.4%` |
| `C3` (`Full AXIOM`) | `1.0000` | `1.0000` | `0.0211` | `0.0419` | `311.3` | `+95.9%` |

* Paired bootstrap: `C3 vs C1` $\Delta\text{AUROC} = +0.0221$ (95% CI `[0.0000, 0.0560]`, $p = 0.135$); `C3 vs C2` $\Delta\text{AUROC} = 0.0000$ ($p = 0.9375$).

**Study 2 (`n = 100`, deterministic `base_input` test-gate `Verify`, $w_v = 0.5$, $w_h = 10.0$, `wrong_accept_loss = 25.0`, `accept_threshold = 0.25`):**

| Policy | Coverage ↑ | Selective Risk ↓ | End-to-End Correct ↑ | Verify Rate | Escalate Rate ↓ | Post-Verify Error | Op. Cost ↓ | Total Loss+Cost ↓ |
|---|---|---|---|---|---|---|---|---|
| `fixed_confidence` | `1.000` | `0.5400` | `0.460` | `0.000` | `0.000` | `0.0000` | **`0.1828`** | `13.6828` |
| `calibrated_confidence` | `0.490` | `0.0612` | `0.460` | `0.000` | `0.510` | `0.0000` | `5.2828` | `6.0328` |
| `verifier_first` (`B4`) | `0.470` | **`0.0213`** | `0.460` | `1.000` | `0.530` | `0.5400` | `5.9828` | `6.2328` |
| **`axiom_no_source`** | `0.470` | **`0.0213`** | `0.460` | `0.050` | `0.530` | `0.6000` | `5.6363` | **`5.8863`** |
| `axiom_full` | `0.470` | **`0.0213`** | `0.460` | `0.430` | `0.530` | `0.9535` | `5.8263` | `6.0763` |

*(Every risk-controlled policy leaked only `1/47` accepted tasks: `HumanEval/22`, which passed `base_input` and failed `plus_input`.)*

### 6.3 Study 2 Extension A — `HumanEval+` with Test-Driven Code Repair

Source: [results/humaneval_plus_50/humaneval_repair_study2_summary.json](../results/humaneval_plus_50/humaneval_repair_study2_summary.json)

* All `53` `base_input`-failing traces were sent to `3` parallel `flash` repair subagents with `(prompt, failing_code, base_failure_detail)` (no `canonical_solution` or `plus_input`).
* **Real Python Execution Repair Rate:** **`43 / 53` passed `base_input`**, **`42 / 53` passed `plus_input` (`79.2%` fully fixed)** — including genuine algorithmic repairs (`HumanEval/36` `fizz_buzz` upgraded to $O(\log_{10} n)$ digit DP; `HumanEval/32` `find_zero` upgraded to scaled Horner bisection).
* **Study 2 Track A with Repair (`w_v = 2.0`, `w_h = 10.0`, `wrong_accept_loss = 25.0`, `accept_threshold = 0.25`):**

| Policy | Coverage ↑ | Selective Risk ↓ | End-to-End Correct ↑ | Verify Rate | Escalate Rate ↓ | Op. Cost ↓ | Total Loss+Cost ↓ |
|---|---|---|---|---|---|---|---|
| `fixed_confidence` | `1.000` | `0.5400` | `0.460` | `0.000` | `0.000` | **`0.1828`** | `13.6828` |
| `calibrated_confidence` | `0.490` | `0.0612` | `0.460` | `0.000` | `0.510` | `5.2828` | `6.0328` |
| `verifier_first` (`B4`) | **`0.900`** | **`0.0222`** | **`0.880`** | `1.000` | **`0.100`** | `3.3153` | `3.8153` |
| `axiom_no_source` | `0.470` | `0.0213` | `0.460` | `0.020` | `0.530` | `5.6563` | `5.9063` |
| **`axiom_full`** | `0.810` | `0.0247` | `0.790` | `0.410` | `0.190` | **`3.1313`** | **`3.6313`** |

* **Takeaway:** Once `Verify` actually *repairs* failing code instead of merely gating it, `axiom_full` flips from slightly trailing `axiom_no_source` to winning by **+34 pts coverage (`0.810` vs. `0.470`), +33 pts end-to-end correctness (`0.790` vs. `0.460`), 45% lower operational cost (`3.13` vs. `5.66`), and lowest total loss+cost overall (`3.6313` vs. `3.8153` `verifier_first`)**.

### 6.4 Study 2 Extension B — `AmbigQA` Track B Human Clarification (`n = 40`)

Source: [results/study2_ambigqa_40/ambigqa_track_b_summary.json](../results/study2_ambigqa_40/ambigqa_track_b_summary.json)

* Dataset: `40` real `sewon/ambig_qa` validation items (`20` `multipleQAs` ambiguous + `20` `singleAnswer` unambiguous), saved in [data/ambigqa_40.jsonl](../data/ambigqa_40.jsonl).
* **Natural Ambiguity Detection (blind bare-question input):** `TP=12`, `FP=10`, `FN=8`, `TN=10` (`precision = 0.5455`, `recall = 0.6000`, `F1 = 0.5714`, `accuracy = 0.5500`).
* **Effect of Simulated Human Clarification (`clarified_question` oracle, answer key never leaked):**
  * Ambiguous slice (`n = 20`): accuracy jumped from **`0.20` → `0.45` (+25 pts)**.
  * Unambiguous slice (`n = 20`): accuracy shifted **`0.40` → `0.35`** (clarifying unambiguous questions wastes human effort).
* **Track B Policy Comparison (`w_v = 2.0`, `w_h = 10.0`, `wrong_accept_loss = 25.0`):**

| Policy | Oracle | End-to-End Accuracy ↑ | Escalate Rate ↓ | Verify Rate | Total Loss+Cost ↓ |
|---|---|---|---|---|---|
| `always_accept` | — | `0.300` | `0.000` | `0.000` | **`17.600`** |
| `fixed_confidence` | Perfect | `0.325` | `0.500` | `0.000` | `21.925` |
| **`axiom_track_b`** | Perfect | **`0.400`** | `0.550` | `0.225` | `20.995` |
| `always_escalate` | Perfect | **`0.400`** | `1.000` | `0.000` | `25.000` |
| **`axiom_track_b`** | 30% noisy | **`0.325`** | `0.550` | `0.225` | `22.870` |
| `always_escalate` | 30% noisy | `0.275` | `1.000` | `0.000` | `28.125` |

* **Takeaway:** `axiom_track_b` matched `always_escalate`'s peak accuracy (`0.400`) with **45% fewer human escalations (`0.55` vs. `1.00`)**, and outperformed `always_escalate` on both accuracy (`0.325` vs. `0.275`) and cost (`22.87` vs. `28.13`) when oracle clarification was 30% noisy.

---

## 7. Study 3: Trajectory-Level Selective Risk Certification & Distribution Shift

Implemented in [src/axiom/risk_control.py](../src/axiom/risk_control.py), unit-tested in [tests/test_study3.py](../tests/test_study3.py) (`8/8` total tests passing), and executed via [experiments/eval_study3.py](../experiments/eval_study3.py) → [results/study3/study3_summary.json](../results/study3/study3_summary.json).

### 7.1 Method & Finite-Sample Power Table

Given a frozen policy and risk score, Study 3 selects the loosest acceptance threshold $\tau \in \{0.00, 0.05, \dots, 1.00\}$ via **fixed-sequence testing** (strict → loose) using the exact one-sided $(1 - \delta)$ Clopper–Pearson upper confidence bound ($\delta = 0.05$) for $\mathrm{Binomial}(n_{\text{acc}}, p)$:

* Thresholds with $n_{\text{acc}} < \lceil \ln(\delta) / \ln(1 - \alpha) \rceil$ have an empty rejection region even at $k = 0$ errors, so skipping them preserves exact family-wise error control $\mathrm{FWER} \le \delta$.
* If no threshold satisfies $\mathrm{UCB}(k, n_{\text{acc}}, \delta) \le \alpha$, the certifier **abstains** (`certified = False`) rather than issuing an invalid guarantee.

| Target $\alpha$ | `0.01` | `0.05` | `0.10` | `0.15` | `0.20` | `0.30` |
|---|---|---|---|---|---|---|
| Min. accepted cal. trajectories ($k=0, \delta=0.05$) | **299** | **59** | **29** | **19** | **14** | **9** |

### 7.2 HotpotQA Certification (50/50 Task-Level Split: 100 cal / 100 test traces)

* **`C1_confidence`** and **`C2_evidence`** abstain at **every** target $\alpha \in \{0.05, 0.10, 0.20, 0.30, 0.40\}$ (best `cal_ucb`: `C1 = 0.642` at `cov = 0.670`; `C2 = 0.437` at `cov = 0.510`).
* **`C3_axiom_envelope`** abstains for $\alpha \le 0.30$ (best `cal_ucb = 0.340`, `cal_cov = 0.390`), and **certifies $\alpha = 0.40$** at $\tau = 0.30$ (`cal_ucb = 0.357`, `cal_cov = 0.470`) → held-out **`test_risk = 0.302 <= 0.40`**, `test_cov = 0.430` (`within_alpha = True`).
* **`axiom_full_trajectory`** (incorporating Study 2 `Verify`) lowers the best `cal_ucb` to **`0.302`** at `cal_cov = 0.760` (missing $\alpha = 0.30$ by just `0.002`), and certifies $\alpha = 0.40$ at $\tau = 1.00$ (`cal_ucb = 0.374`, `cal_cov = 1.000`, held-out `test_risk = 0.360 <= 0.40`, `within_alpha = True`).

### 7.3 HotpotQA Distribution-Shift Robustness (NOT Covered Guarantees)

| Shift Regime (`C3`) | $\alpha$ | Certified? | $\tau$ | Test Risk | Test Cov. | Within $\alpha$? |
|---|---|---|---|---|---|---|
| `clean -> injected` | `0.20, 0.30` | No (abstain) | — | — | `0.000` | — |
| `clean -> injected` | `0.40` | Yes | `1.00` | **`1.000`** | `1.000` | **No (`False`)** |
| `unseen_corrupt_upstream` | `0.20, 0.30` | No (abstain) | — | — | `0.000` | — |
| `unseen_corrupt_upstream` | `0.40` | Yes | `0.35` | `0.000` | **`0.000`** | `True` (fail-safe refusal) |

* **Takeaway:** Calibrating on clean traces alone fails catastrophically under fault injection (`test_risk = 1.000` vs. target `0.40`), proving empirically that exchangeability cannot be skipped. Conversely, when calibrated across clean + 3 other failure modes, `C3` safely refuses all 25 unseen `corrupt_upstream_claim` traces (`test_cov = 0.000`).

### 7.4 HumanEval+ with Test-Driven Repair (25/25 Task-Level Split: 50 cal / 50 test traces)

| Method | $\alpha$ | Certified? | $\tau$ | Cal. UCB | Cal. Cov. | Test Risk | Test Cov. | Within $\alpha$? |
|---|---|---|---|---|---|---|---|---|
| `C1_confidence` | `0.05, 0.10` | No (abstain) | — | `0.117` | `0.480` | — | `0.000` | — |
| `C1_confidence` | `0.15` | Yes | `0.05` | `0.117` | `0.480` | `0.083` | `0.480` | `True` |
| `C1_confidence` | `0.25` | Yes | `0.95` | `0.176` | `0.500` | `0.120` | `0.500` | `True` |
| **`axiom_full_with_repair`** | `0.05` | No (abstain) | — | `0.074` | `0.780` | — | `0.000` | — |
| **`axiom_full_with_repair`** | **`0.10`** | **Yes** | **`0.90`** | **`0.074`** | **`0.780`** | **`0.048`** | **`0.840`** | **`True`** |
| **`axiom_full_with_repair`** | `0.15, 0.25` | Yes | `0.95` | `0.146` | `0.820` | `0.130` | `0.920` | `True` |

* **Takeaway:** `axiom_full_with_repair` unlocks **certified $\alpha = 0.10$ risk control** (where `C1` must abstain) with held-out **`test_risk = 0.048`** and **`0.840` coverage**, and delivers **+0.42 to +0.44 coverage** over `C1` at $\alpha = 0.15\text{–}0.25$.

---

## 8. Study 4: AXIOM vs. Selective Verifier-First Baseline (`B4`)

Implemented in [experiments/eval_study4.py](../experiments/eval_study4.py) → [results/study4/study4_summary.json](../results/study4/study4_summary.json). Compares `axiom_full` head-to-head against the **strong selective** `verifier_first` (`B4`) baseline (which verifies only `C1`-uncertain items, rather than blindly verifying 100%) across verification cost $w_v \in \{0.5, 1.0, 2.0, 4.0, 8.0\}$ with $w_h = 10.0$ and $L_{\text{wrong}} = 25.0$.

### 8.1 HotpotQA Cost-Crossover Sweep (`n = 200`, no deterministic tests)

| $w_v$ | `axiom_full` Total ↓ | `axiom_full` (Ver / Esc) | `verifier_first` (`B4`) Total ↓ | `B4` (Ver / Esc) | Diff (`AXIOM − B4`) | Winner |
|---|---|---|---|---|---|---|
| `0.5` | **`7.789`** | `0.58 / 0.12` | `13.414` | `0.20 / 0.06` | **`-5.625`** | **AXIOM** |
| `1.0` | **`7.997`** | `0.51 / 0.12` | `13.517` | `0.20 / 0.06` | **`-5.520`** | **AXIOM** |
| `2.0` | **`8.474`** | `0.49 / 0.12` | `13.722` | `0.20 / 0.06` | **`-5.248`** | **AXIOM** |
| `4.0` | **`9.405`** | `0.47 / 0.14` | `14.132` | `0.20 / 0.06` | **`-4.726`** | **AXIOM** |
| `8.0` | **`9.177`** | `0.07 / 0.50` | `14.952` | `0.20 / 0.06` | **`-5.775`** | **AXIOM** |

### 8.2 HumanEval+ with Test-Driven Repair Cost-Crossover Sweep (`n = 100`)

| $w_v$ | `axiom_full` Total ↓ | `axiom_full` (Ver / Esc) | `verifier_first` (`B4`) Total ↓ | `B4` (Ver / Esc) | Diff (`AXIOM − B4`) | Winner |
|---|---|---|---|---|---|---|
| `0.5` | `3.005` | `0.43 / 0.19` | **`2.485`** | `0.51 / 0.07` | `+0.520` | `B4` |
| `1.0` | `3.200` | `0.41 / 0.19` | **`2.740`** | `0.51 / 0.07` | `+0.460` | `B4` |
| `2.0` | `3.610` | `0.41 / 0.19` | **`3.250`** | `0.51 / 0.07` | `+0.360` | `B4` |
| `4.0` | `4.498` | `0.39 / 0.18` | **`4.270`** | `0.51 / 0.07` | `+0.228` | `B4` |
| `8.0` | **`6.160`** | `0.00 / 0.51` | `6.310` | `0.51 / 0.07` | **`-0.150`** | **AXIOM** |

* **Takeaway:** On open-ended multi-hop QA, `axiom_full` beats selective `verifier_first` at **every** verification cost (**−4.73 to −5.78** total loss + cost). On code with repair, selective `verifier_first` (running cheap tests only on the `51%` `C1`-uncertain items) wins when verification is cheap ($w_v \le 4.0$), and `axiom_full` crosses over once verification is expensive ($w_v = 8.0$). At matched certified risk targets (Study 3), `axiom_full` certifies $\alpha = 0.10$ on HumanEval+ (risk `0.048`, cov `0.840`) and $\alpha = 0.40$ on HotpotQA where `C1` abstains.
* **`B5` (`PropUQ-MAS`) status:** External repo `yaokunliu/PropUQ-MAS` (EMNLP 2026, `arXiv:2608.22130`) not executed here because no `OPENAI_API_KEY` is configured.

---

## 9. Study 5: Verifier Independence & Correlated Verification Failures

Implemented in [prepare_study5.py](../experiments/prepare_study5.py) and [eval_study5.py](../experiments/eval_study5.py) → [results/study5/study5_summary.json](../results/study5/study5_summary.json). Evaluates **100 real natural HotpotQA tasks** (`28` natural `Agent B` errors, **no ground truth leaked**) across four verifier regimes, plus **50 natural HumanEval+ tasks** graded by deterministic Python `base_input` tests against hidden `plus_input` truth.

| Condition | Model Overlap | Pass Rate | $R_v = P(\text{Wrong} \mid \text{Pass})$ ↓ | False Approval ↓ | Ver. Err. ↓ | Fixed | Both Wrong | $\phi$ Corr. |
|---|---|---|---|---|---|---|---|---|
| `V1_self_verify_flash` | Same model (anchored) | `0.95` | `0.263` | `0.893` | `0.28` | `0` | `28/28` | **`+1.000`** |
| `V2_indep_flash` | Same family, separate instance | `0.93` | `0.269` | `0.893` | `0.29` | `0` | `28/28` | **`+0.976`** |
| **`V3_indep_pro`** | Stronger tier (`pro`, blind) | `0.87` | **`0.207`** | **`0.714`** | **`0.26`** | **`3`** | `25/28` | **`+0.900`** |
| `V4_indep_flash_lite` | Lighter tier (`flash_lite`, blind) | `1.00` | `0.680` | `1.000` | `0.68` | `2` | `26/28` | `+0.332` |
| **`V5_det_base_tests` (HE+)** | Deterministic Python | `0.94` | **`0.021`** | **`0.250`** | `0.02` | — | — | — |

* **Key Findings:**
  1. **A second copy of the same model is not independent:** `V1` (anchored) had $\phi = +1.000$ and approved `89.3%` of errors (`0/28` fixed); even blind separate-instance `V2` stayed at $\phi = +0.976$ (`0/28` fixed).
  2. **Stronger tier helps:** Blind `pro` (`V3`) dropped $R_v$ from `0.269` → **`0.207`**, false approvals from `89.3%` → **`71.4%`**, and fixed `3/28` errors. (Note: strict HotpotQA exact-match contributes to high shared $\phi$ across models.)
  3. **Weaker independence backfires:** `flash_lite` (`V4`) showed lower $\phi$ (`+0.332`) solely from high noise (`68%` error rate, `100%` pass rate), driving $R_v$ up to **`0.680`**.
  4. **Deterministic checks dominate:** Python unit tests achieved $R_v = \mathbf{0.021}$ and only `25%` false approval (`1/4` edge-case failure).

### 9.1 Cross-Vendor Extension (3 Distinct Vendors on Stratified 50 Natural HotpotQA Tasks)

Executed via [run_study5_cross_vendor.py](../experiments/run_study5_cross_vendor.py) and [eval_study5_cross_vendor.py](../experiments/eval_study5_cross_vendor.py) → [study5_cross_vendor_summary.json](../results/study5/study5_cross_vendor_summary.json). Evaluates **ALL 28 natural `Agent B` errors + 22 randomly sampled natural correct tasks = 50 items** across **Google**, **OpenAI open-weights (`openai/gpt-oss-120b`, Groq)**, and **Alibaba Qwen (`qwen/qwen3.8-27b`, Groq)** using only 21–22 requests per Groq model (`78–79/100` requests conserved; zero keys logged).

| Verifier Regime | Vendor Family | Pass | $R_v \downarrow$ | False Appr. ↓ | Ver. Err. ↓ | Fixed | $\phi$ Error Corr. ↓ |
|---|---|---|---|---|---|---|---|
| `V1_self_flash` | Google (same, anchored) | `0.92` | `0.543` | `0.893` | `0.56` | `0/28` | **`+1.000`** |
| `V2_blind_flash` | Google (same, blind) | `0.90` | `0.556` | `0.893` | `0.56` | `0/28` | **`+1.000`** |
| **`V3_blind_pro`** | Google (stronger tier) | `0.82` | **`0.439`** | **`0.714`** | **`0.50`** | `3/28` | `+0.886` |
| `V4_blind_flash_lite` | Google (lighter tier) | `1.00` | `0.760` | `1.000` | `0.76` | `2/28` | `+0.445` |
| **`V6_blind_gpt_oss_120b`** | OpenAI open-weights (Groq) | `0.98` | `0.551` | `0.964` | `0.56` | `3/28` | **`+0.756`** |
| **`V7_blind_qwen3_8_27b`** | Alibaba Qwen (Groq) | `0.98` | `0.510` | `0.964` | `0.52` | **`5/28`** | **`+0.681`** |
| **`V9_codex_gpt_tera_5_6`** | OpenAI / Codex (blind) | `0.96` | **`0.500`** | `0.929` | `0.52` | `4/28` | `+0.761` |
| `V8_2of3_consensus` | `pro + gpt-oss-120b + qwen3.8` | `0.94` | `0.511` | `0.893` | — | — | — |

* **Token-F1 (`< 0.5`) highlight for `V9` (`results/study5/study5_v9_codex_summary.json`):** `V9` achieved the **lowest error correlation of any accurate verifier ($\phi = \mathbf{+0.500}$)** and fixed the **most real Token-F1 errors (`4/10`, `mean_F1 = 0.729`, `R_v = 0.188`)** — yet still passed `96%` of items at raw $\tau = 0.25$, reinforcing that vendor independence must be paired with calibration.

* **Cross-Vendor Takeaway:** True vendor diversity **substantially lowers correlated error** ($\phi$: `+1.000` → `+0.756` on OpenAI `gpt-oss-120b`, **`+0.681`** on Alibaba `qwen3.8-27b`) and fixes up to **`5/28`** errors that `flash` never catches. However, **overconfident verifier self-scores** (`pass = 0.98` on both Groq models) still approve `96.4%` of mistakes at $\tau = 0.25$, confirming that **cross-vendor diversity must be paired with calibrated uncertainty / risk control** (or deterministic checks, $R_v = 0.021$). Note that `V8` 2-of-3 consensus still reflects shared strict exact-match failures (`R_v = 0.511`).

### 9.2 HotpotQA Token-F1 Re-Scoring & `N = 300` Unpaired Single-Trace Certification

Implemented in [eval_hotpotqa_token_f1.py](../experiments/eval_hotpotqa_token_f1.py) → [token_f1_summary.json](../results/hotpotqa_token_f1/token_f1_summary.json) and [eval_study3_n300.py](../experiments/eval_study3_n300.py) → [study3_n300_summary.json](../results/study3_n300/study3_n300_summary.json).

* **Partial-Span Recovery on Original `100` Natural HotpotQA Tasks:** **18 of 28** apparent EM "errors" had official normalized `Token-F1 >= 0.5` (e.g., `"New York City"` vs. `"Greenwich Village, New York City"`, `F1 = 0.75`; `"3,677"` vs. `"3,677 seated"`, `F1 = 0.80`). Natural error rate drops from **`28%` → `10%`** (`mean Token-F1 = 0.8662`).
* **Study 1 AUROC (EM vs. `Token-F1 < 0.5`):** `C0`: `0.5915` → **`0.6198`**; `C1`: `0.6015` → **`0.6334`**; `C2`: `0.8105` → **`0.8618`**; **`C3`: `0.8937` → `0.9579`**.
* **Study 5 Cross-Vendor (`50` stratified, `Token-F1 < 0.5`):** `V3` (`pro`) drops $R_v$ to **`0.098`** (`mean_F1 = 0.766`, `3/10` fixed, $\phi = +0.677$); `V6` (`gpt-oss-120b`) reaches `R_v = 0.184` (`mean_F1 = 0.720`, `2/10` fixed, $\phi = +0.750$); `V7` (`qwen3.8-27b`) reaches `R_v = 0.245` (`2/10` fixed, $\phi = \mathbf{+0.616}$); `V1`/`V2` (`flash`) remain $\phi = +1.000$ (`0/10` fixed).
* **`N = 300` Unpaired Single-Trace HotpotQA Certification (`180 cal / 120 test`, ZERO pairing!):** Overall EM error = `0.3433`, `Token-F1 < 0.5` error = **`0.1233`**, mean `Token-F1 = 0.8303`.

| Metric | $\alpha$ | Certified? | $\tau$ | Cal. (`k / n`) | Cal. UCB | Test Risk | Test Cov. | Within $\alpha$? |
|---|---|---|---|---|---|---|---|---|
| Exact Match | `0.05–0.30` | No (abstain) | — | `30 / 129` | `0.302` | — | `0.000` | — |
| `Token-F1 < 0.5` | `0.05, 0.10` | No (abstain) | — | `9 / 129` | `0.119` | — | `0.000` | — |
| **`Token-F1 < 0.5`** | **`0.15`** | **Yes** | **`0.15`** | **`16 / 162`** | **`0.146`** | **`0.084`** | **`0.892`** | **`True`** |
| `Token-F1 < 0.5` | `0.20, 0.30` | Yes | `1.00` | `24 / 180` | `0.182` | `0.108` | `1.000` | `True` |

### 9.3 Reviewer-Response Stress Tests & Independent Pipeline Audits

Implemented in [tests/test_pipeline_audit.py](../tests/test_pipeline_audit.py) (`13/13` total `pytest` passing) and [experiments/eval_reviewer_stress_tests.py](../experiments/eval_reviewer_stress_tests.py) → [stress_tests_summary.json](../results/reviewer_audit/stress_tests_summary.json).

* **Anti-Leakage & Integrity Audit (`13/13` passing):** Confirmed zero `ground_truth`/`is_wrong` keys in all blind inputs (`Stage 2`, `Study 2`, `Study 5`, `V9`, `N=300`), exact 50-task ID bijection across `gpt-oss-120b`/`qwen3.8-27b`/`gpt-tera-5.6`, disjoint `cal`/`test` splits, exact `Token-F1` edge cases, and Clopper–Pearson monotonicity/power bounds.
* **Task-Clustered Bootstrap (`2,000` `task_id` resamples):** `C3 vs C1`: **`+0.2922`**, 95% CI **`[0.2352, 0.3491]`**, **`p < 0.0005`**; `C3 vs C2`: **`+0.0831`**, 95% CI **`[0.0434, 0.1279]`**, **`p < 0.0005`**.
* **Noisy Uncertainty-Label Sweep (`0%`–`50%` flipped `predicted_source`, 20 seeds):** `axiom_full` stays below `axiom_no_source` (`8.5996`) across all noise rates (`8.46–8.59`), with escalation rising smoothly `0.125 → 0.197`.
* **Dropped-Dependency Perturbation (`corrupt_upstream_claim` → `C2`):** Total cost rises **`8.4741 → 10.2561 (+1.7820)`**, selective risk rises **`0.2686 → 0.3600 (+0.0914)`**.
* **`3 × 3 × 3` Cost-Model Grid (`27` cells):** `axiom_full` beats selective `B4` in **`27/27`** cells and beats `axiom_no_source` in **`14/27`** cells (competitive/loses when `w_h = 5.0` is very cheap).

### 9.4 Bucket 3 Zero-Cost Upgrades: Shift Detection, Joint Utility & Local Latency

Implemented in [src/axiom/shift_detector.py](../src/axiom/shift_detector.py), [tests/test_shift_detector.py](../tests/test_shift_detector.py) (`16/16` total `pytest` passing), and [experiments/eval_bucket3_upgrades.py](../experiments/eval_bucket3_upgrades.py) → [bucket3_upgrades_summary.json](../results/reviewer_audit/bucket3_upgrades_summary.json).

* **#14 Runtime Distribution-Shift Detector (`KS α=0.01`, `PSI ≥ 0.25`):**
  * `in_distribution_50_50`: `KS = 0.080` (`p = 0.908`), `PSI = 0.043` → **`HALT = False`**
  * `clean -> injected`: `KS = 0.910` (`p = 2.60e-44`), `PSI = 10.336` → **`HALT = True`**
  * `seen -> unseen_corrupt_upstream`: `KS = 0.606` (`p = 4.55e-08`), `PSI = 7.311` → **`HALT = True`**
* **#18–19 Joint Effective-Repair Score `(fixed / errors) × (1 − R_v)` (Token-F1):** `V9 gpt-tera-5.6` **`0.325`** > `V3 pro` **`0.271`** > `V6 gpt-oss-120b` `0.163` > `V7 qwen3.8-27b` `0.151` > `V4 flash_lite` `0.120` > `V1/V2 flash` `0.000`.
* **#22 Local Deterministic CPU Overhead:** Policy routing **`0.0049 ms/item`**; shift detector (`n=100`) **`1.032 ms/batch`**; Clopper–Pearson certification **`0.718 ms/call`**.

---

## 10. Honest Methodological Audit & Limitations Observed

1. **Injected vs. Natural Errors (`HotpotQA`):** On `HotpotQA`, `C3` beat `C2` decisively overall (`0.8937` vs. `0.8105`, $p = 0.0000$) primarily by catching explicit `dependency_status: "corrupted_upstream"` and `uncertainty` flags; on the `100` un-injected runs (`28` natural errors), `C3` (`0.6066`) and `C2` (`0.6223`) tied because silent unflagged errors leave metadata looking nominal.
2. **Code Mutation Visibility (`HumanEval+`):** The `_orig_*` wrapper mutation in `build_humaneval_traces.py` was inspectable directly in Python source (`C0` AUROC `0.9805`), and unit-test results in `C2` already reached `1.0000` AUROC.
3. **Model-Tier Diversity vs. Cross-Vendor Families:** Study 5 tested same-model anchored (`flash`), separate-instance (`flash`), lighter-tier (`flash_lite`), and stronger-tier (`pro`) verifiers plus deterministic Python; true cross-vendor families (e.g., Anthropic/OpenAI/open-weights) and `PropUQ-MAS` (`B5`) still require external API keys.
4. **`HotpotQA` Exact-Match Strictness:** Spot-checking trace `5a8e3ea95542995a26add48d` showed `"New York City"` marked `is_wrong=True` against `"Greenwich Village, New York City"`, inflating apparent `post_verify_error` and shared error correlation $\phi$ across verifiers.
5. **Non-Repairing `Verify` on `HumanEval+`:** In `HumanEval+` Study 2, `Verify` acted solely as a pass/fail `base_input` gate without code regeneration, explaining why `axiom_no_source` (`5.8863`) slightly beat `axiom_full` (`6.0763`).
6. **Token Overhead vs. End-to-End Token Savings:**
   * *Per message*, `C3` uses more tokens: `271.7` vs. `50.6` (`C1`, `+221.1` tok / `+437%`) and `26.6` (`C0`, `+920.9%`) on short `HotpotQA` answers (`+95.9%` vs. `C0` on longer `HumanEval+` code).
   * *End-to-end*, a full HotpotQA verification re-read costs `~1,195` tokens (`~1,145` prompt + `50` output, measured on Groq). **Break-even:** skipping `221.1 / 1,195 = 18.5%` of verifications.
   * At matched `26.9%` risk on HotpotQA: `verifier_all` uses **`1,245.6` tok/task**, while `axiom_full` (`49.5%` verify) uses **`863.2` tok/task (`−30.7%` saved)**. At `15%` verify (clean `N=300` workload, `12.3%` F1 error), `axiom_full` uses **`450.9` tok/task (`−63.8%` saved)**.

---

## 11. Reproducibility & Remaining External-API Work

```powershell
# 1. Automated unit & integration tests (8/8 passing)
uv run pytest -v

# 2. Offline Study 1 & Study 2 dry runs
uv run python experiments/run_study1.py --benchmark hotpotqa --n-tasks 100 --mock --out-dir results/study1_hotpotqa_mock
uv run python experiments/run_study2.py --mock --out-dir results/study2_mock

# 3. Re-compute all real Studies 1-5 reports from saved artifacts
uv run python experiments/eval_study2_hotpotqa.py
uv run python -m experiments.eval_humaneval_plus
uv run python -m experiments.eval_humaneval_study1_and_2
uv run python -m experiments.eval_study3
uv run python -m experiments.eval_study4
uv run python -m experiments.eval_study5
```

**Note on Study 3 Split Structure:** Task-level splitting guarantees calibration and test sets are disjoint across tasks; within each split, the two traces per task (clean + injected) are paired, so finite-sample bounds should be interpreted as task-clustered pilot certifications pending larger $N \ge 300$ task runs.

**Remaining External-API Benchmark Work:**
* Cross-vendor multi-model API run (`Agent A` != `Agent B` != `Verifier`) + live `PropUQ-MAS` (`B5`, `yaokunliu/PropUQ-MAS`) comparison once API keys are available.
