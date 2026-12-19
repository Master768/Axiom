---
topic: axiom-literature
type: academic-lit
decision: Verify Section 22 citations, baseline code availability, and novelty overlap for AXIOM
preset: standard
created: 2026-12-14T22:44
---

- (decision) Approved Plan Gate: academic-lit / explore, standard preset (3 breadth-first subagents, max 8 sources/round, depth 2, normal validation). Dimensions: (1) Section 22 Citation & Baseline Audit, (2) State of the Art & Novelty Overlap, (3) Methods, Limitations & Reproducibility.
- (source) Dim 1 (R1+R2): ACL Anthology, arXiv, NeurIPS, ICLR, GitHub (20 search queries)
- (source) Dim 2 (R1+R2): arXiv, OpenReview, IEEE e-Science, ACL Anthology (16 search queries)
- (source) Dim 3 (R1+R2): arXiv, ACL Anthology, PMLR/ICML, NeurIPS, GitHub (16 search queries)
- (claim) ref=[1] status=verified class=sota pub=2025-07 — SAUP is peer-reviewed at ACL 2025 (2025.acl-long.302, arXiv:2412.01033), evaluated on HotpotQA, StrategyQA, and MMLU; no standalone official GitHub repo found.
- (claim) ref=[2] status=verified class=sota pub=2026-08 — PropUQ-MAS is peer-reviewed at EMNLP 2026 (2026.emnlp-main.891, arXiv:2608.22130) with official code at github.com/yaokunliu/PropUQ-MAS.git, evaluated on GSM8K, MedQA, and MBPP-Plus.
- (claim) ref=[3] status=verified class=sota pub=2026-02 — Uncertainty Quantification in LLM Agents (arXiv:2602.05073) is accepted at ACL with official code at github.com/deeplearning-wisc/agentuq.
- (claim) ref=[4] status=unverified class=sota pub=2026-09 — Uncertainty Quantification for LLM Agents: A Taxonomy, an Evaluation Protocol, and an Empirical Study (arXiv:2609.07395) is an arXiv preprint with no peer-reviewed venue or dedicated paper repo found.
- (claim) ref=[5] status=verified class=sota pub=2026-05 — CAGE-Cal (arXiv:2605.30653) is an arXiv preprint with live GitHub code at github.com/J-Huang01/Communication-Aware-Graph-Calibration-for-Multi-Agent-LLMs.
- (claim) ref=[6] status=verified class=seminal pub=2024-01 — Conformal Risk Control (Angelopoulos et al.) is published at ICLR with official code at github.com/aangelopoulos/conformal-risk.
- (claim) ref=[7] status=verified class=seminal pub=2023-12 — EvalPlus (HumanEval+ and MBPP+) is published at NeurIPS 2023 with official code at github.com/evalplus/evalplus.
- (claim) ref=[8] status=verified class=sota pub=2025-09 — PROV-AGENT is peer-reviewed at IEEE e-Science 2025 and extends W3C PROV + MCP telemetry for agentic provenance.
- (claim) ref=[9] status=verified class=sota pub=2025-01 — No retrieved paper combines all three AXIOM pillars (provenance contracts + 3-action delegation by uncertainty source + trajectory conformal risk control); closest overlaps are Budgeted Act-or-Defer (2-action), ConfAgents (2-way CP triage), ConformalGuard (false-block bounds), and TSC.
- (claim) ref=[14] status=verified class=sota pub=2025-01 — UProp has public code at github.com/jinhaoduan/UProp (HotpotQA, StrategyQA, AgentBench); UMAS is NeurIPS peer-reviewed; MASCAL is an arXiv preprint (ID/code unverified); MARGIN was not found.
- (claim) ref=[17] status=verified class=sota pub=2025-07 — Peer-reviewed ICML work shows multi-agent LLM debate undergoes sharp phase transitions into biased consensus above critical conformity thresholds, mitigated by model heterogeneity.
- (event) Synthesis complete: 10 verified claims, 1 unverified, 0 overturned. Citations checked.
