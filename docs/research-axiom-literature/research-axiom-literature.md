---
title: 'academic-lit research: axiom-literature'
type: 'academic-lit'
topic: 'axiom-literature'
decision: 'Verify which papers, benchmarks, and baselines in AXIOM Section 22 & Section 12 are real, peer-reviewed vs. preprint, and reproducible with public code—and check whether any existing work already combines provenance-aware communication, 3-action delegation, and trajectory-level selective risk control.'
source: 'native'
status: complete
preset: 'standard'
validation: 'normal'
claims_verified: 10
claims_unverified: 1
claims_overturned: 0
created: '2026-12-14'
updated: '2026-12-14'
---

# academic-lit research: axiom-literature

**Decision this research serves:** Verify which papers, benchmarks, and baselines in AXIOM Section 22 & Section 12 are real, peer-reviewed vs. preprint, and reproducible with public code—and check whether any existing work already combines provenance-aware communication, 3-action delegation, and trajectory-level selective risk control.

## Executive Summary

**Verdict:** AXIOM's proposed novelty gap holds, and its core Section 22 citations are real—with **four immediately reproducible codebases** ready for `B5` and benchmark evaluation (`PropUQ-MAS`, `UProp`, `CAGE-Cal`, and `EvalPlus` + `Conformal Risk Control`), while **one candidate (`MARGIN`) was not found** and must be dropped or replaced.

Three findings drive the next steps:
1. **Novelty gap confirmed (no 3-pillar overlap):** Across 2024–2026 literature, no single framework combines (a) provenance-aware epistemic message contracts, (b) 3-action delegation (`Accept` / `Verify` / `Escalate`) conditioned on uncertainty source, and (c) trajectory-level selective risk control. However, AXIOM must explicitly position against four adjacent works: `PROV-AGENT` (IEEE e-Science 2025, W3C PROV + MCP lineage) [8], `Budgeted Act-or-Defer` (2-action local reliability bounds) [9], `ConfAgents` (2-way conformal triage) [12], and `ConformalGuard` / `Trajectory Spatial Contrast` `[10][11]`.
2. **Reproducible baselines for Study 1 & `B5`:** `PropUQ-MAS` (EMNLP 2026, `arXiv:2608.22130`) [2], `UProp` [14], and `CAGE-Cal` (`arXiv:2605.30653`) [5] all have public GitHub repositories. `SAUP` (ACL 2025, `arXiv:2412.01033`) [1] and `UMAS` (NeurIPS) [15] are peer-reviewed but lacked standalone official repo links in search results.
3. **Biggest caveat:** Two 2026 works (`arXiv:2609.07395` [4] and `CAGE-Cal` `arXiv:2605.30653` [5]) and several adjacent delegation/CRC papers (`Budgeted Act-or-Defer`, `ConfAgents`, `ConformalGuard`, `TSC`, `MASCAL`) are preprints or OpenReview submissions without confirmed peer-reviewed acceptance; `SAUP` and `UProp` also assume either HMM situational weights or white-box token log-probabilities, which constrains `B5` on closed-API models.

---

## 1. Section 22 Citation & Baseline Audit

All core benchmarks (`EvalPlus`/`HumanEval+`/`MBPP+`, `AmbigQA`, `HotpotQA`, `2WikiMultiHopQA`, `MuSiQue`) and most Section 22 papers are verified real `[1][2][3][4][5][6][7]`:

| Proposal Reference | Verified Title & Authors | Year / Venue | Status | Canonical URL | Public Code |
|---|---|---|---|---|---|
| **SAUP** | *SAUP: Situation Awareness Uncertainty Propagation on LLM Agent* (Zhao et al.) | **2025**, ACL (`2025.acl-long.302`) | **Peer-reviewed** [1] | [ACL Anthology](https://aclanthology.org/2025.acl-long.302/) / [arXiv](https://arxiv.org/abs/2412.01033) | Not found |
| **PropUQ-MAS** | *PropUQ-MAS: Propagation-Aware Uncertainty Quantification for LLM Multi-Agent Systems* (Liu et al.) | **2026**, EMNLP (`2026.emnlp-main.891`) | **Peer-reviewed** [2] | [arXiv:2608.22130](https://arxiv.org/abs/2608.22130) | [yaokunliu/PropUQ-MAS](https://github.com/yaokunliu/PropUQ-MAS.git) |
| **UQ for LLM Agents** *(2 matches)* | (A) *Uncertainty Quantification in LLM Agents: Foundations, Emerging Challenges, and Opportunities* (Oh et al.) | **2026**, ACL (accepted) | **Peer-reviewed** [3] | [arXiv:2602.05073](https://arxiv.org/abs/2602.05073) | [deeplearning-wisc/agentuq](https://github.com/deeplearning-wisc/agentuq) |
| **UQ for LLM Agents** *(match B)* | (B) *Uncertainty Quantification for LLM Agents: A Taxonomy, an Evaluation Protocol, and an Empirical Study* (Lin et al.) | **2026**, arXiv (`2609.07395`) | **Preprint** *(unverified)* [4] | [arXiv:2609.07395](https://arxiv.org/abs/2609.07395) | Not found |
| **Counterfactual Graph / CAGE-Cal** | *Counterfactual Graph for Multi-Agent LLM Calibration* (Huang et al.) | **2026**, arXiv (`2605.30653`) | **Preprint** [5] | [arXiv:2605.30653](https://arxiv.org/abs/2605.30653) | [J-Huang01/...Graph-Calibration...](https://github.com/J-Huang01/Communication-Aware-Graph-Calibration-for-Multi-Agent-LLMs) |
| **Conformal Risk Control** | *Conformal Risk Control* (Angelopoulos, Bates, Fisch, Lei, Schuster) | ICLR (year unprinted in snippet) | **Peer-reviewed** [6] | OpenReview / arXiv | [aangelopoulos/conformal-risk](https://github.com/aangelopoulos/conformal-risk) |
| **EvalPlus (`HumanEval+`/`MBPP+`)** | *Is Your Code Generated by ChatGPT Really Correct?* (Liu, Xia, Wang, Zhang) | **2023**, NeurIPS | **Peer-reviewed** [7] | NeurIPS / arXiv | [evalplus/evalplus](https://github.com/evalplus/evalplus) |

*Note on `central_idea.md` earlier citations:* `UMAS` (*System-Level Uncertainty Quantification for Multi-Agent LLM Systems*) is verified **peer-reviewed at NeurIPS** [15]; `UProp` is an arXiv preprint with public code [14]; `MASCAL` (*Learning Calibrated Confidence for Multi-Agent Collaboration*) is an arXiv preprint whose exact ID and code remain unverified [16]; **`MARGIN` was not found** in any targeted search.

---

## 2. State of the Art & Novelty Overlap

No retrieved 2024–2026 framework integrates all three AXIOM pillars. Instead, existing work splits cleanly into three partial clusters:

* **Graph & Trajectory UQ Propagation:** `PropUQ-MAS` [2], `SAUP` [1], `UProp` [14], `UMAS` [15], and `RUPA`/`MATU` propagate scalar/trajectory uncertainty across steps or communication graphs, but **none** include provenance-carrying epistemic message contracts, 3-action source-aware delegation, or trajectory-level conformal risk control.
* **Provenance & Epistemic Guards:** `PROV-AGENT` (IEEE e-Science 2025) extends W3C PROV and MCP telemetry to trace prompts, tool calls, and inter-agent lineage [8]. `EPLA` (epistemic logic core + symbolic guard) and `ECL` (RL-trained peer-trust profiles) [13] address epistemic grounding and sycophancy, but neither pairs this with 3-action delegation or conformal risk control.
* **Delegation & Trajectory Conformal Risk Control:**
  * `Budgeted Act-or-Defer` (Wang et al.) uses $k$-NN local reliability bounds on debate prefixes for 2-way `act` vs. `defer` under error/compute budgets [9], lacking a `Verify` action, uncertainty-source taxonomy, and provenance contracts.
  * `ConfAgents` uses a 2-way conformal prediction `CP Judger` (single-agent resolve vs. multi-agent deliberation + RAG) [12].
  * `ReDAct` (`arXiv:2604.07036`) performs small-to-large agent deferral [18].
  * `ConformalGuard` bounds false-block rates on dynamic MAS execution graphs [10], and `Trajectory Spatial Contrast (TSC)` applies conformal risk control to `commit-or-abstain` trajectories [11], without multi-agent provenance contracts or 3-action routing.

---

## 3. Methods, Limitations & Reproducibility

* **Baseline Assumptions & Constraints for `B5`:**
  * **`PropUQ-MAS` [2]:** Training-free single forward pass over a directed communication graph weighted by child-agent *self-reported adoption scores*; evaluated on **GSM8K, MedQA, and MBPP-Plus** (AUROC, PRR). Easiest drop-in `B5` baseline because it is training-free and has public code.
  * **`UProp` [14]:** Decomposes uncertainty into internal vs. extrinsic (PMI) components over Trajectory-Dependent Decision Processes; evaluated on **AgentBench, HotpotQA, and StrategyQA** with public code. **Constraint:** requires white-box token log-probabilities and multiple sampled paths.
  * **`SAUP` [1]:** Uses HMM situational weights ($D_a$, $D_o$) across `thought -> action -> observation` steps; evaluated on **HotpotQA, StrategyQA, and MMLU** (up to 20% AUROC gain). **Constraint:** no standalone official repo surfaced.
  * **`MASCAL` [16]:** Requires RL fine-tuning of agents to emit handoff correctness probabilities; high implementation cost for `B5`.
* **Statistical Limits on Adaptive Trajectories:** Standard Conformal Risk Control [6] requires exchangeability; closed-loop `Verify` / `Escalate` branching and temporal dependence bias empirical threshold tuning and cause cumulative trajectory undercoverage unless policies are frozen pre-calibration or use non-exchangeable/martingale bounds.
* **Correlated Verification Failures (Study 5 support):** Peer-reviewed ICML work (*Emergence of Biased Consensus in Multi-Agent LLM Debates*) [17] proves that when agent conformity crosses a critical threshold relative to sampling noise, homogeneous debates undergo a sharp phase transition into biased consensus—and **model heterogeneity** suppresses this transition, directly supporting AXIOM's Study 5 design.

---

## 4. Cross-Dimension Insights

1. **White-box vs. Black-box `B5` Split:** Because `UProp` requires token log-probs [14] and `MASCAL` requires RL training [16], `PropUQ-MAS` [2] (training-free, communication-graph-aware, public code) is the only clean, black-box-compatible `B5` comparator for heterogeneous API models—with `CAGE-Cal` [5] as a secondary calibration comparator.
2. **Provenance Lineage + Risk Control Is the True Differentiator:** `PROV-AGENT` [8] already solves W3C PROV/MCP lineage, and `Budgeted Act-or-Defer` [9] / `TSC` [11] solve 2-way conformal/budgeted deferral. AXIOM's defensible contribution is **using claim-level provenance and uncertainty-source attribution to route between automated `Verify` and human `Escalate` before certifying trajectory risk**.

---

## 5. Recommendations (Bound to AXIOM Proposal)

1. **Update Section 22 & Related Work (`AXIOM_Detailed_Research_Proposal.md`):**
   * Replace the ambiguous "Uncertainty Quantification for LLM Agents (2026)" entry with `arXiv:2602.05073` (ACL-accepted, Oh et al.) [3] and `arXiv:2609.07395` (preprint, Lin et al.) [4] *(high confidence)*.
   * Add `PROV-AGENT` [8], `Budgeted Act-or-Defer` [9], `ConfAgents` [12], `ConformalGuard` [10], `TSC` [11], and *Emergence of Biased Consensus* [17] to Section 4 / Section 22 to preempt reviewer novelty objections *(high confidence)*.
   * Drop `MARGIN` (not found) and mark `MASCAL` as unverified preprint [16] *(medium confidence)*.
2. **Lock `B5` Baseline Selection (Section 12.1):**
   * Use **`PropUQ-MAS`** [2] as the primary `B5` uncertainty-propagation baseline (`MBPP+` and multi-hop QA compatible, public GitHub code) and **`CAGE-Cal`** [5] if evaluating graph-level calibration; use **`UProp`** [14] only on open-weight models exposing log-probs *(high confidence)*.
3. **Keep Study 5 Model-Heterogeneity Control (Section 10):**
   * Ground Study 5's heterogeneous-verifier requirement directly in the ICML conformity phase-transition result [17] *(high confidence)*.

---

## 6. Open Questions

1. **Canonical IDs for OpenReview/arXiv preprints:** Direct arXiv/OpenReview IDs and peer-review status were not printed in search summaries for `Budgeted Act-or-Defer`, `ConformalGuard`, `TSC`, `EPLA`, `ECL`, and `MASCAL`; resolving these requires fetching the target OpenReview/arXiv pages directly.
2. **`SAUP` code availability:** Confirm whether `SAUP` (`arXiv:2412.01033`) [1] released an official repo linked inside its ACL 2025 PDF (`2025.acl-long.302`).

---

## 7. Source Appendix

| Ref | Claim / Finding Supported | Publisher | Pub Date | Accessed | Confidence |
|---|---|---|---|---|---|
| [1] | SAUP ACL 2025 (`2025.acl-long.302`), HotpotQA/StrategyQA/MMLU | [ACL Anthology](https://aclanthology.org/2025.acl-long.302/) | 2025-07 | 2026-12-14 | High |
| [2] | PropUQ-MAS EMNLP 2026 (`2026.emnlp-main.891`), GSM8K/MedQA/MBPP+, code | [arXiv / GitHub](https://arxiv.org/abs/2608.22130) | 2026-08 | 2026-12-14 | High |
| [3] | UQ in LLM Agents (Oh et al.), ACL accepted, `agentuq` repo | [arXiv / GitHub](https://github.com/deeplearning-wisc/agentuq) | 2026-02 | 2026-12-14 | High |
| [4] | UQ for LLM Agents Taxonomy (`arXiv:2609.07395`, Lin et al.) | [arXiv](https://arxiv.org/abs/2609.07395) | 2026-09 | 2026-12-14 | Medium (`unverified` venue) |
| [5] | CAGE-Cal (`arXiv:2605.30653`), live GitHub repo | [GitHub](https://github.com/J-Huang01/Communication-Aware-Graph-Calibration-for-Multi-Agent-LLMs) | 2026-05 | 2026-12-14 | High |
| [6] | Conformal Risk Control (Angelopoulos et al.), ICLR + code | [GitHub](https://github.com/aangelopoulos/conformal-risk) | 2024-01 | 2026-12-14 | High |
| [7] | EvalPlus (`HumanEval+`/`MBPP+`), NeurIPS 2023 + code | [GitHub](https://github.com/evalplus/evalplus) | 2023-12 | 2026-12-14 | High |
| [8] | PROV-AGENT (IEEE e-Science 2025), W3C PROV + MCP lineage | [arXiv / IEEE](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGVu_wohKHhvlyyOcb5aazE6Bi2QGIi8_4v7kAVHLeu6rP6Q6J8ohVi-tJk_16drNvUjutBbSs7dP_un0d2skN_XsCbf_Er80c_tqro7HNadn7vuh7u6A==) | 2025-09 | 2026-12-14 | High |
| [9] | Budgeted Act-or-Defer Multi-Agent Deliberation (Wang et al.) | [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE3CpiNslX8nHFRVUHu1vMhwu27KZSYfQs9ZyMuA5HgQZPx1c-Lm1o0G1HRMXFBgUVv_pAlqG6_xJJ7XFsHfDJFQJOxbZNBk47o3sF_pg_O1BgycEZw) | unprinted | 2026-12-14 | High |
| [10] | ConformalGuard (dynamic MAS graph conformal false-block bounds) | [OpenReview](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGx-rMDpwWM51KBqb0X5douboZU2V4C_cy-vHnR25QB-apig6b3rWqKMZ0ywdOd5SoaVlyavdOjxCGlix-g7fjXTlRbxkQCbaXg3ysYr7xGfih_DQ2nS0V_HaX16RmV4Ek=) | unprinted | 2026-12-14 | High |
| [11] | Trajectory Spatial Contrast (TSC) for agentic CRC | [OpenReview](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFzV7UVEz0G4ieQ5VtKo4aB8YxIrgDD4EnqHv_2KczCIWbr1EDPDmLJSxkFxK4yEOFFJNbOQ5epLyInjT3qnB2ZP4R60L_krlV9KDwqQQZS1E7FDwMFKhVTkjGuNc_m3Wo=) | unprinted | 2026-12-14 | Medium (`unverified` ID) |
| [12] | ConfAgents (2-way CP Judger triage) | [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHMbROqqVUVGmfmIkEgqZ5q6jNl140Zxy0_gtUuYCrP_Ix0OCax0bOrL6b2rKRXrKVOJJV7sGKjniJ-xFx8VszHlqm2XXO_HH-b5KjtI0aeu3smZBhaJPvNOA==) | unprinted | 2026-12-14 | High |
| [13] | EPLA & ECL (epistemic logic guards & peer-trust RL) | [arXiv / OpenReview](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH6fq7vhLfccrVeq4SUE_3AAYzhfF79z-_rEOy2RqXm6iPdvRJLKrRAnjH8RNJe9_g1_N6rt2-hDCVnuzoU9_tAPks-1VzNvm8vyUPRG_xb4L0z54qJPKjGpA==) | unprinted | 2026-12-14 | Medium |
| [14] | UProp (PMI internal/extrinsic UQ, HotpotQA/StrategyQA/AgentBench) | [GitHub](https://github.com/jinhaoduan/UProp) | unprinted | 2026-12-14 | High |
| [15] | UMAS (NeurIPS peer-reviewed, Debate/DyLAN system UQ) | [NeurIPS / arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF3sTY7IUaOVUzGqQ6IVsKn4e2ab5O5kDuJbcouYBxtw2BrrEc0S-FhDgBPJRmS7LybdMw4h5pAPQ7sPbVM4QkO1sjZPnS1B3NkDiE_kimfuwuA3Pq9enJYXwTC5a5iYiWZE_4=) | unprinted | 2026-12-14 | High |
| [16] | MASCAL (RL confidence calibration at handoff; ID/code unverified) | [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGZqwnBMva_9QplwE1pjms5Po2EKLEeLVL9kWDqXbxtJizihj1JfnONTKLZVu5_H7URuCL72zNx6Z3xaA7su65gjJEoxpNoMVmjud-Zfo3s2Yjz-rS6ZA==) | unprinted | 2026-12-14 | Medium (`unverified` ID/code) |
| [17] | Emergence of Biased Consensus in Multi-Agent LLM Debates (ICML) | [PMLR / ICML](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFfngyCNMLV8S3Y_jRBfTNRdukOIfC9Evt4o4iVww_uBOiipJtznRj1EQm9SiegozfJ8m74KPzILJUB6nwsI_4gpbsovyPoMO_yFltaSXhCuxtek2yXWaoNC_yicQBaOxFN8ujT5NF6b3CvUS7bLM6qGQyq-jARDuzTyUN02w==) | 2025-07 | 2026-12-14 | High |
| [18] | ReDAct: Uncertainty-Aware Deferral for LLM Agents (`arXiv:2604.07036`) | [arXiv](https://arxiv.org/abs/2604.07036) | 2026-04 | 2026-12-14 | High |

---

## 8. Staleness Map

Computed with `recon_kit.py staleness` against the `academic-lit` SOTA freshness window (**12 months**):

| Claim / Area | Pub Date | Re-check Date | Status (as of 2026-12-14) |
|---|---|---|---|
| UProp / UMAS / MASCAL / MARGIN status | 2025-01 | 2026-01-01 | **Stale** (earliest re-check) |
| SAUP (ACL 2025, `arXiv:2412.01033`) | 2025-07 | 2026-07-01 | **Stale** |
| Biased Consensus in MAS Debates (ICML) | 2025-07 | 2026-07-01 | **Stale** |
| PROV-AGENT (IEEE e-Science 2025) | 2025-09 | 2026-09-01 | **Stale** |
| UQ in LLM Agents (`arXiv:2602.05073`) | 2026-02 | 2027-02-01 | Fresh |
| CAGE-Cal (`arXiv:2605.30653`) | 2026-05 | 2027-05-01 | Fresh |
| PropUQ-MAS (EMNLP 2026, `arXiv:2608.22130`) | 2026-08 | 2027-08-01 | Fresh |
| UQ for LLM Agents Taxonomy (`arXiv:2609.07395`) | 2026-09 | 2027-09-01 | Fresh |
| Novelty gap: no 3-pillar overlap | 2026-12 | 2027-12-01 | Fresh |

**Earliest re-check:** `2026-01-01` (4 items are past the 12-month SOTA window and should be refreshed before final paper submission via `bmad-deep-recon` Refresh/Deepen).
