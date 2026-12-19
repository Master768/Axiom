# AXIOM: Provenance-Aware Epistemic Interoperability for Risk-Controlled Multi-Agent Delegation

## 1. Research objective

The objective of AXIOM is to investigate whether multi-agent LLM systems
become more reliable when agents communicate the **origin, evidence,
dependencies, and uncertainty of their outputs**, rather than
communicating only a conclusion and a confidence score.

The research will develop and evaluate a framework with three connected
capabilities:

1.  **Epistemic communication:** A structured message contract that
    captures what an agent claims, why it claims it, and which upstream
    results it depends on.
2.  **Risk-aware delegation:** A policy that decides whether to Accept,
    Verify, or Escalate an agent's output.
3.  **Trajectory-level risk control:** A method for controlling the
    error rate among accepted results across complete multi-agent
    executions.

The central question is:

> Does provenance-aware uncertainty communication provide enough
> improvement in reliability and decision-making to justify its
> additional computational, communication, and human-intervention costs?

The proposal is designed as an empirical research project. It does not
assume that AXIOM will outperform simpler systems; it defines
experiments that can establish whether its central claims are true.

## 2. Research problem and motivation

Multi-agent systems increasingly divide complex tasks among specialized
agents. One agent may retrieve information, another may reason over it,
and another may produce the final result.

This delegation creates an important reliability problem: **an agent
receiving information often cannot distinguish a well-supported result
from a plausible but unreliable result.**

Consider a workflow:

``` text
Agent A — Research
       |
       v
Agent B — Analysis
       |
       v
Agent C — Final response
```

If Agent A uses incorrect evidence, Agent B may reason correctly from a
false premise, and Agent C may produce a convincing but incorrect
answer.

A scalar confidence score does not reveal whether the problem is missing
evidence, flawed reasoning, inherited uncertainty, or ambiguous
requirements.

These uncertainty sources require different responses:

  -----------------------------------------------------------------------
  Uncertainty source                  Suitable intervention
  ----------------------------------- -----------------------------------
  Missing evidence                    Retrieve additional information

  Reasoning uncertainty               Independent reasoning or
                                      deterministic checks

  Inherited uncertainty               Trace and verify upstream
                                      dependencies

  Requirement ambiguity               Ask the user for clarification

  Unknown source                      Investigate selectively or abstain
  -----------------------------------------------------------------------

AXIOM investigates whether representing these distinctions explicitly
improves the decisions agents make.

## 3. Research hypotheses

-   **H1 --- Provenance value:** Provenance and dependency information
    improve downstream correctness prediction compared with calibrated
    local confidence alone.
-   **H2 --- Delegation value:** Uncertainty-aware selection among
    Accept, Verify, and Escalate reduces unnecessary verification and
    human intervention while maintaining a specified selective-risk
    target.
-   **H3 --- Trajectory risk control:** A trajectory-level calibration
    procedure can control selective error under clearly specified
    statistical assumptions, even when the agent workflow includes
    dependencies and branching.
-   **H4 --- Verification reliability:** The benefit of provenance-aware
    verification depends on verifier independence and evidence quality;
    treating every verification result as equally trustworthy will
    produce avoidable false assurance.
-   **H5 --- Cost-effectiveness:** AXIOM's reliability improvements
    justify its communication and computation overhead under at least
    some realistic cost settings.

These hypotheses are deliberately falsifiable. Failure to demonstrate an
improvement over the strongest baseline would be a meaningful research
result.

## 4. Related work and research positioning

The literature makes AXIOM's research question more precise: uncertainty
propagation in agents is already being studied, so AXIOM should not
claim that it is the first framework to propagate uncertainty.

Relevant research directions include:

-   **Uncertainty propagation in LLM agents:** Step-level uncertainty
    estimation and propagation across multi-step reasoning.
-   **Multi-agent uncertainty quantification:** Combining local
    uncertainty with inherited uncertainty across communication
    structures.
-   **Trajectory-level calibration:** Evaluating whether step-level
    calibration translates into reliability over complete agent
    trajectories.
-   **Correlated agent errors:** Studying false consensus and shared
    blind spots after agents communicate.
-   **Conformal risk control:** Statistical methods for controlling
    expected loss under explicit sampling and loss assumptions.
-   **Selective prediction and learning-to-defer:** Deciding when a
    system should answer, abstain, or transfer a decision to a human.

### Proposed research gap

The strongest defensible novelty is not simply uncertainty propagation.
It is the **integration and evaluation of provenance-aware
communication, uncertainty-specific intervention, verifier reliability,
and trajectory-level selective-risk control in one delegation policy**.

Literature verification (2024–2026) confirms that no single retrieved
framework combines all three pillars, though AXIOM must explicitly
position against three partial clusters:

-   **Graph and trajectory UQ propagation:** `SAUP` (ACL 2025,
    `arXiv:2412.01033`), `PropUQ-MAS` (EMNLP 2026, `arXiv:2608.22130`),
    `UProp`, and `UMAS` (NeurIPS) propagate uncertainty across steps or
    communication graphs, without provenance-carrying message contracts,
    3-action source-aware delegation, or trajectory conformal risk
    control.
-   **Provenance and epistemic guards:** `PROV-AGENT` (IEEE e-Science
    2025) extends W3C PROV and MCP telemetry for end-to-end agentic
    lineage, while `EPLA` and `ECL` explore epistemic logic guards and
    peer-trust profiles, without 3-action delegation or trajectory
    selective-risk certification.
-   **2-way delegation and trajectory conformal risk control:**
    `Budgeted Act-or-Defer` (2-action `act`/`defer` with local $k$-NN
    bounds), `ConfAgents` (2-way conformal triage), `ConformalGuard`
    (dynamic-graph false-block bounds), and `Trajectory Spatial Contrast`
    apply conformal bounds without claim-level provenance contracts or
    uncertainty-source routing between `Verify` and `Escalate`.
-   **Correlated verification failures:** Peer-reviewed ICML work
    (*Emergence of Biased Consensus in Multi-Agent LLM Debates*) shows
    homogeneous debates undergo sharp phase transitions into biased
    consensus above critical conformity thresholds, mitigated by model
    heterogeneity (directly motivating Study 5).

  -----------------------------------------------------------------------
  Existing research direction         AXIOM's intended extension
  ----------------------------------- -----------------------------------
  Step-level uncertainty estimation   Use uncertainty in delegation
                                      decisions across an execution graph

  Uncertainty propagation             Preserve evidence provenance and
                                      explicit upstream claim
                                      dependencies

  Multi-agent calibration             Select among acceptance,
                                      verification, and human escalation

  Agent agreement and confidence      Evaluate verifier dependence and
                                      false assurance

  Conformal risk control              Investigate selective risk at the
                                      complete workflow level

  Agent evaluation                    Measure reliability jointly with
                                      communication and intervention
                                      costs
  -----------------------------------------------------------------------

This is a proposed research gap, not yet a proven absence in the
literature. A systematic related-work review must test whether existing
frameworks already implement some or all of these combinations.

### Literature review tasks

1.  Search recent work on uncertainty quantification in LLM agents and
    multi-agent systems.
2.  Review selective classification, conformal risk control, and
    learning-to-defer.
3.  Review provenance tracking, evidence attribution, and data lineage
    in distributed systems.
4.  Identify existing multi-agent protocols and message formats.
5.  Verify every paper's title, authors, year, venue, identifier, and
    code availability.
6.  Build a comparison matrix covering problem, assumptions, method,
    datasets, metrics, limitations, and reproducibility.
7.  Avoid claiming novelty until direct overlaps have been checked.

## 5. Research questions and measurable hypotheses

  -----------------------------------------------------------------------
  Question                Hypothesis              Primary measurement
  ----------------------- ----------------------- -----------------------
  RQ1: Does provenance    H1: Dependency and      AUROC, AUPRC, Brier
  help?                   evidence features       score
                          improve prediction of   
                          downstream errors.      

  RQ2: Does uncertainty   H2: Source-aware        Selective risk,
  type help?              intervention            coverage, action
                          outperforms a           accuracy
                          confidence-only policy. 

  RQ3: Can risk be        H3: A frozen trajectory Upper confidence bound
  controlled?             policy can achieve a    on selective risk
                          target risk under its   
                          calibration             
                          assumptions.            

  RQ4: Does AXIOM save    H5: It improves the     Cost per task,
  resources?              cost--coverage          coverage, Pareto
                          trade-off at matched    frontier
                          risk.                   

  RQ5: Is verification    H4: Verification        Post-verification
  reliable?               effectiveness depends   error, false assurance
                          on its independence and 
                          evidence quality.       
  -----------------------------------------------------------------------

**Primary endpoint:** selective risk at a prespecified target alpha.

**Secondary endpoints:** acceptance coverage, end-to-end task success,
cost per task, escalation rate, and post-verification error.

The research should report both accepted-output risk and overall task
completion. A system that accepts almost nothing can achieve a low
selective risk without being useful.

## 6. Proposed system architecture

AXIOM will be implemented as a middleware layer between agents rather
than as a new foundation model.

``` text
                    TASK INPUT
                         |
                         v
              MULTI-AGENT EXECUTION
             Research / Reason / Execute
                         |
                         v
                EPISTEMIC MESSAGE
       Claim | Confidence | Evidence | Provenance
              Dependencies | Uncertainty
                         |
                         v
                AXIOM DECISION ENGINE
                 /        |        \
                v         v         v
             ACCEPT    VERIFY   ESCALATE
                \         |         /
                 \        |        /
                         v
             RISK-CONTROL AND MONITOR
           Calibration | Audit | Cost tracking
                         |
                         v
                OUTPUT OR ABSTENTION
```

### 6.1 System modules

  -----------------------------------------------------------------------
  Module                              Responsibility
  ----------------------------------- -----------------------------------
  Agent orchestrator                  Assigns tasks and manages execution

  Message serializer                  Creates and validates epistemic
                                      messages

  Provenance tracker                  Maintains upstream claim and
                                      evidence references

  Uncertainty assessor                Estimates uncertainty source and
                                      reliability

  Verification manager                Selects and executes verification
                                      methods

  Delegation policy                   Selects Accept, Verify, or Escalate

  Risk controller                     Applies calibrated acceptance
                                      criteria

  Cost monitor                        Records model, tool, and human
                                      costs
  -----------------------------------------------------------------------

### 6.2 Execution graph

Each agent interaction will be recorded as a node in a directed graph.
An edge A → B means that agent B used a claim or evidence item produced
by agent A.

Each node records:

-   Agent identity and model configuration.
-   Input claim references.
-   Output claim references.
-   Evidence and tool references.
-   Uncertainty assessment.
-   Verification outcome.
-   Final action.

This allows the system to trace a final incorrect answer back to its
upstream dependencies.

A key implementation decision is to track **claim-level dependencies**,
not merely agent-level dependencies. An agent may produce five claims,
of which only one is incorrect. Treating all five as equally unreliable
would unnecessarily reduce acceptance.

## 7. Epistemic message contract

AXIOM introduces a lightweight message envelope containing six fields:

1.  **Claim:** The information or result being communicated.
2.  **Confidence:** Sender-reported confidence, treated as an unverified
    claim.
3.  **Evidence:** Supporting observations, references, tool outputs, or
    test results.
4.  **Provenance:** The origin and method used to produce the result.
5.  **Dependencies:** Relevant upstream agents, claims, and evidence.
6.  **Uncertainty:** A proposed uncertainty category and verification
    status.

Uncertainty categories include:

-   Missing evidence.
-   Reasoning uncertainty.
-   Inherited uncertainty.
-   Requirement ambiguity.
-   Unknown or unclassified uncertainty.

### 7.1 Concrete JSON schema example

``` json
{
  "claim": {
    "content": "The generated function passes the provided tests.",
    "claim_id": "claim_001",
    "type": "code_result"
  },
  "confidence": {
    "value": 0.82,
    "source": "sender_reported",
    "calibration_status": "unverified"
  },
  "evidence": {
    "items": [
      {
        "type": "test_result",
        "reference": "test_run_001",
        "result": "passed"
      }
    ]
  },
  "provenance": {
    "agent_id": "agent_02",
    "model_id": "model_identifier",
    "method": "code_generation_and_execution",
    "tool_calls": ["python_executor"]
  },
  "dependencies": {
    "upstream_claim_ids": ["claim_000"],
    "dependency_status": "inherited"
  },
  "uncertainty": {
    "proposed_source": "missing_evidence",
    "receiver_assessment": "unclassified",
    "verification_status": "partially_verified"
  }
}
```

### 7.2 Classification ownership

The sender proposes an uncertainty category when producing a message.
The receiver treats this classification as a hypothesis rather than
ground truth.

The receiver performs lightweight checks using available metadata and
evidence. It only conducts deeper diagnosis when the uncertainty could
change the delegation decision. If the source cannot be established, it
remains unclassified.

This avoids requiring the receiver to repeat the sender's entire
reasoning process.

Classification accuracy, additional tokens, latency, and verification
overhead will be measured separately. Optional fields and compact
dependency references will keep communication overhead manageable.

**Initial engineering target:** median envelope overhead below 10% of
transmitted message tokens. This is a target to evaluate, not a
scientific guarantee.

## 8. Three-action delegation policy

The receiving agent chooses among three actions:

### Accept

Use the result when its estimated risk satisfies the applicable
acceptance criteria.

### Verify

Resolve uncertainty using deterministic tests, external tools,
retrieval, or independent agents.

### Escalate

Request human clarification when uncertainty cannot be resolved reliably
through available automated methods.

The policy considers evidence quality, provenance, dependencies,
uncertainty type, verification availability, and intervention cost.

### 8.1 Escalation protocol

Two separate experimental tracks will be used because abstaining and
asking a human to clarify are fundamentally different outcomes.

**Track A --- Selective-risk evaluation (primary):**

When an agent selects Escalate, the trajectory terminates with an
abstention.

-   The result is not counted as accepted.
-   Acceptance coverage decreases.
-   The escalated case is not silently counted as a correct answer.
-   Human intervention cost is reported separately.

This measures whether AXIOM can control the risk of the outputs it
actually accepts.

**Track B --- Human-clarification evaluation (secondary):**

When an agent selects Escalate, a simulated human oracle provides a
clarification drawn from a human-annotated reference.

-   The oracle supplies only information that a real user could
    reasonably provide.
-   It does not reveal the answer or solve the task.
-   The agent resumes execution after receiving clarification.
-   Oracle response time and human effort are recorded.
-   Oracle accuracy is assumed to be correct for the primary simulation,
    with sensitivity experiments introducing incomplete or incorrect
    clarification.

This measures whether escalation improves task completion and whether
its human cost is justified.

The two tracks must be reported separately. The simulated oracle must
never be used to improve the primary selective-risk result.

## 9. Mathematical formulation

### 9.1 Delegation decision

For each claim c, define an observed feature vector:

\[ x_c = \[q_c,e_c,p_c,d_c,u_c,v_c\] \]

where:

-   (q_c): reported and calibrated confidence features.
-   (e_c): evidence quality.
-   (p_c): provenance features.
-   (d_c): dependency features.
-   (u_c): uncertainty-source features.
-   (v_c): verification history.

The policy estimates:

\[ `\hat `{=tex}r_c=P(`\text{Wrong}`{=tex}`\mid `{=tex}x_c) \]

It also estimates whether verification is likely to resolve the
uncertainty and the cost of each intervention.

A conceptual decision rule is:

\[ a\^\* = `\arg`{=tex}`\min`{=tex}\_{a`\in`{=tex}{A,V,E}} `\left[
\mathbb{E}(L\mid x_c,a)+C(a)
\right]`{=tex}\]

where:

-   (A): Accept.
-   (V): Verify.
-   (E): Escalate.
-   (L): task loss.
-   (C(a)): intervention cost.

The loss function should account for incorrect acceptance, unnecessary
verification, and unnecessary escalation.

This is a starting formulation, not a claim that the three action costs
or probabilities are already known. They must be estimated or specified
through experiments.

### 9.2 Selective risk

Let (g(x)) be the acceptance decision and (f(x)) the final answer.

\[ R\_{`\text{sel}`{=tex}}= P(f(X)`\neq `{=tex}Y`\mid `{=tex}g(X)=1) \]

\[ `\text{Coverage}`{=tex}=P(g(X)=1) \]

The target is:

\[ R\_{`\text{sel}`{=tex}}`\leq`{=tex}`\alpha`{=tex} \]

Both values must be reported together. A low risk with negligible
coverage is not a successful delegation system.

Also report the joint accepted-error probability:

\[ R\_{`\text{joint}`{=tex}}= P(g(X)=1, f(X)`\neq `{=tex}Y) \]

These are different quantities and must not be treated as
interchangeable.

### 9.3 Calibration and certification procedure

AXIOM will use three separate data partitions:

1.  **Development:** Train the risk estimator and select the policy
    structure.
2.  **Calibration/certification:** Choose and certify the acceptance
    threshold.
3.  **Final test:** Evaluate the frozen system on unseen trajectories.

A practical certification procedure is:

1.  Freeze the complete delegation policy, including branching and
    stopping rules.
2.  Select a candidate acceptance threshold using development data.
3.  Apply the frozen policy to independent certification trajectories.
4.  Count accepted trajectories and incorrect accepted outputs.
5.  Calculate a one-sided finite-sample upper confidence bound for
    selective risk.
6.  Certify the threshold only if the upper bound is at most alpha.
7.  Otherwise raise the threshold, collect additional independent
    certification data under a prespecified procedure, or abstain.

For a fixed threshold and independent or exchangeable trajectories, an
exact binomial upper confidence bound can be used as a transparent
initial certification method. More advanced conformal risk-control
methods can be investigated where their loss and sampling assumptions
apply.

**Important limitation:** This does not guarantee validity under
arbitrary distribution shift, arbitrary adaptive threshold selection, or
repeated tuning on the certification set. If thresholds are repeatedly
tested, the protocol must account for multiple testing or use fresh
certification data. Distribution-shift experiments will be reported as
robustness evaluations, not as covered guarantees unless an appropriate
shift-aware method is established.

## 10. Experimental methodology

The experiments will be divided into five studies.

### Study 1 --- Does provenance improve uncertainty estimation?

**Objective:** Determine whether evidence provenance and dependency
information help predict downstream errors.

Compare four information conditions:

  Condition   Information available to receiver
  ----------- -----------------------------------
  C0          Claim only
  C1          Claim + confidence
  C2          Claim + confidence + evidence
  C3          Full AXIOM envelope

The same underlying agent outputs should be used across conditions
wherever possible. This prevents differences in generation quality from
being confused with the effect of the communication format.

**Controlled failure injection:**

-   Remove relevant evidence.
-   Insert incorrect evidence.
-   Introduce flawed intermediate reasoning.
-   Corrupt an upstream claim.
-   Introduce conflicting sources.
-   Change the task requirements.

**Measurements:**

-   AUROC and AUPRC for predicting incorrect downstream claims.
-   Brier score and calibration error.
-   Error propagation across agent hops.
-   Accuracy of identifying the original failure source.
-   Additional message tokens and processing latency.

**Expected result:** C3 should outperform C1 if provenance and
dependencies provide useful information beyond scalar confidence.

If C3 does not outperform C2, the full six-field contract may be
unnecessarily complicated. This is an important design decision the
experiment should resolve.

### Study 2 --- Does uncertainty-specific delegation improve decisions?

**Objective:** Test whether identifying uncertainty sources improves
action selection.

Compare:

1.  Fixed confidence threshold.
2.  Calibrated confidence-only policy.
3.  Confidence plus deterministic verifier-first policy.
4.  AXIOM with uncertainty-source features.
5.  AXIOM without uncertainty-source features.

The fourth and fifth conditions isolate the contribution of uncertainty
classification.

**Example scenarios:**

  Scenario                                Expected preferred action
  --------------------------------------- ---------------------------
  Missing evidence, retrieval available   Verify
  Suspected reasoning error               Verify independently
  Incorrect upstream dependency           Trace and verify
  Ambiguous user requirement              Escalate
  Well-supported, low-risk result         Accept
  Unknown uncertainty source              Verify or abstain

The preferred action is a research hypothesis, not an inflexible rule.
The policy must be evaluated on actual task outcomes and costs.

**Measurements:**

-   Selective risk.
-   Acceptance coverage.
-   Verification success rate.
-   Human escalation rate.
-   Action-selection accuracy against annotated scenarios.
-   Cost per completed task.

### Study 3 --- Can AXIOM control risk over complete trajectories?

**Objective:** Determine whether a full-trajectory risk-control
procedure can meet its specified selective-risk target.

Test different workflow structures:

-   Sequential: A → B → C.
-   Parallel: A → {B, C} → D.
-   Branching workflows with conditional verification and escalation.

**Variables to manipulate:**

-   Number of agent hops.
-   Number of upstream dependencies.
-   Branching factor.
-   Frequency of injected errors.
-   Verification frequency.
-   Model diversity.
-   Tool failure rate.

**Distribution-shift conditions:**

-   Longer workflows than those in calibration.
-   Previously unseen failure types.
-   New tool errors.
-   Different model combinations.
-   Higher proportions of ambiguous tasks.

**Candidate risk targets:**

\[ `\alpha`{=tex}`\in`{=tex}{0.01,0.05,0.10} \]

These are candidate targets, not guaranteed achievable targets. A strict
target may result in very low coverage or no certifiable acceptance
threshold.

**Measurements:**

-   Certified selective-risk upper bound.
-   Observed selective risk on the test set.
-   Acceptance coverage.
-   Number of trajectories required for certification.
-   Risk and coverage as workflow depth increases.

A central result should be a risk--coverage curve showing how
reliability changes as AXIOM becomes more or less selective.

### Study 4 --- Does AXIOM outperform the verifier-first baseline?

**Objective:** Test the strongest counter-argument directly.

The verifier-first baseline will use:

1.  Mandatory deterministic validation wherever available.
2.  Calibrated scalar confidence for cases without deterministic
    validation.
3.  A fixed or calibrated escalation threshold.

AXIOM will use the same models, tools, task budgets, and risk targets.

  Evaluation dimension         Verifier-first        AXIOM
  ---------------------------- --------------------- -------------------
  Confidence                   Calibrated            Calibrated
  Evidence provenance          Not required          Explicit
  Dependency tracking          Not required          Explicit
  Uncertainty classification   No                    Yes
  Verification                 Deterministic first   Uncertainty-aware
  Human escalation             Threshold-based       Cost-sensitive
  Risk certification           Same procedure        Same procedure

**Primary comparison:** cost and acceptance coverage at matched
certified selective-risk targets.

If AXIOM achieves the same coverage and cost as the verifier-first
system, its additional complexity is not justified.

If AXIOM reduces costs at similar risk, or increases coverage at similar
cost and risk, that is evidence for its value.

### Study 5 --- Does verifier independence matter?

**Objective:** Investigate correlated verification failures.

Compare:

-   Same model verifying its own output.
-   Same model family with a separate verifier instance.
-   Different model family.
-   Deterministic verification.
-   Independent evidence retrieval.
-   Combined deterministic and independent-model verification.

Introduce controlled errors that are difficult for the original model to
recognize.

Measure:

\[
R_v=P(`\text{Wrong}`{=tex}`\mid`{=tex}`\text{Verification passed}`{=tex})
\]

Also measure the proportion of incorrect outputs that are incorrectly
approved by the verifier.

Record model-family overlap, shared prompts, shared context, common
evidence sources, and repeated tool dependencies. These are imperfect
proxies for dependence, so the experiment should also measure empirical
error correlation directly.

**Expected result:** Different verification methods will have different
error profiles. AXIOM should not assume that a second agent is
automatically independent.

## 11. Dataset and data preparation plan

The initial benchmark should prioritize verifiable ground truth rather
than maximizing the number of datasets.

### 11.1 Core benchmarks

  Dataset           Purpose                                Recommended initial sample
  ----------------- ------------------------------------ ----------------------------
  HumanEval+        Code correctness                         Full available benchmark
  MBPP+             Code correctness                         Full available benchmark
  HotpotQA          Multi-hop reasoning                                    500--1,000
  2WikiMultiHopQA   Structured multi-hop reasoning                         500--1,000
  MuSiQue           Multi-step compositional reasoning                     500--1,000
  AmbigQA           Ambiguous question interpretation                        150--300

EvalPlus expands HumanEval and MBPP with substantially more test cases,
making it more suitable than relying only on their original small test
suites.

HotpotQA, 2WikiMultiHopQA, and MuSiQue provide complementary multi-hop
reasoning settings.

AmbigQA specifically studies ambiguous questions and alternative
interpretations. It is useful for studying ambiguity, although it does
not fully replace ambiguous task instructions.

These sample counts are proposed starting targets, not claims about full
dataset sizes. Final counts should follow a pilot and power analysis.

### 11.2 Human-annotated ambiguity dataset

Construct a small additional dataset of realistic agent instructions.

Examples:

-   "Delete the old files." Which files are old?
-   "Send the latest report." Which report and to whom?
-   "Update the database." Which records and what changes?
-   "Use the cheaper option." Is cost the only priority?

Each example should contain:

-   Original instruction.
-   Missing or ambiguous requirement.
-   Acceptable interpretations.
-   Whether clarification is necessary.
-   A reference clarification.
-   A task-success criterion.

Use at least two independent annotators for each example, with
adjudication for disagreements. Avoid treating every underspecified
request as ambiguous: some can be resolved using available context.

### 11.3 Data splitting

Use task-level separation, not random splitting of individual agent
messages.

A recommended starting design:

-   Development: 50%.
-   Calibration/certification: 25%.
-   Final test: 25%.

The exact split and sample sizes should be finalized after a pilot and
power analysis. Keep all trajectories derived from the same task or
closely related variants in one partition to prevent leakage.

For robustness experiments, create separate shifted test sets and report
them independently.

## 12. Baselines and ablation experiments

### 12.1 Main baselines
  ID   Baseline
  ---- -------------------------------------------------------------
  B0   Single-agent execution
  B1   Multi-agent execution without confidence
  B2   Multi-agent execution with raw confidence
  B3   Calibrated scalar confidence
  B4   Calibrated confidence + deterministic verifier-first gating
  B5   Existing uncertainty-propagation method (primary: `PropUQ-MAS`
       [EMNLP 2026, training-free]; secondary: `CAGE-Cal` for graph
       calibration, `UProp` on open-weight models with log-probs)
  B6   Fixed-threshold escalation
  B7   AXIOM full system

`PropUQ-MAS` (`arXiv:2608.22130`, `yaokunliu/PropUQ-MAS`) is selected as
the primary `B5` baseline because it is peer-reviewed (EMNLP 2026),
training-free, compatible with black-box API models, and evaluated on
`MBPP+` with public code. `UProp` (`jinhaoduan/UProp`) requires white-box
token log-probabilities and is restricted to open-weight runs; `SAUP`
(ACL 2025) lacked a standalone official repository in literature checks.

### 12.2 Ablation experiments
Remove one component at a time:
  Experiment   Component removed
  ------------ -----------------------------------
  A1           Provenance
  A2           Dependency graph
  A3           Uncertainty-source classification
  A4           Verification history
  A5           Cost-sensitive decision policy
  A6           Trajectory-level risk controller

These experiments identify which components actually contribute to
performance.

**Critical comparison:** AXIOM must be compared against both a
confidence-only system and a strong verifier-first system. Beating a
weak baseline would not establish the proposed contribution.

## 13. Statistical analysis plan
The evaluation should use repeated runs where model generation is
stochastic. Record seeds, model versions, decoding settings, prompts,
and tool versions.

For each system, report:

-   Point estimates.
-   95% confidence intervals.
-   Accepted sample counts.
-   Number of errors among accepted results.
-   Cost distributions.
-   Paired comparisons on identical tasks.

Use paired bootstrap confidence intervals or other suitable paired tests
for task-level performance differences. For selective-risk
certification, use the prespecified one-sided upper confidence procedure
rather than substituting a conventional accuracy confidence interval.

Pre-register:

-   Primary endpoint.
-   Risk target.
-   Calibration procedure.
-   Baseline configurations.
-   Cost definitions.
-   Exclusion criteria.
-   Statistical comparisons.

If several datasets or risk targets are evaluated, distinguish
confirmatory comparisons from exploratory ones and account for multiple
comparisons where appropriate.

### 13.1 Cost model

Track raw operational quantities before converting them into a single
cost:

\[ C\_{`\text{raw}`{=tex}}=
(C\_{`\text{tokens}`{=tex}},C\_{`\text{tool}`{=tex}},T\_{`\text{human}`{=tex}},T\_{`\text{wall}`{=tex}})
\]

A scenario-specific weighted cost can then be calculated:

\[ C\_{`\text{total}`{=tex}}= w_iC\_{`\text{inference}`{=tex}}+
w_vC\_{`\text{verification}`{=tex}}+ w_hC\_{`\text{human}`{=tex}} \]

Weights must be specified before the final evaluation. Report
sensitivity across multiple plausible cost settings and always show the
raw quantities and Pareto frontiers.

## 14. Implementation technology and prototype design

The prototype should be small, reproducible, and easy to modify. It does
not require training a new foundation model.

### 14.1 Recommended technology stack

  -----------------------------------------------------------------------
  Component               Suggested technology    Reason
  ----------------------- ----------------------- -----------------------
  Programming language    Python                  ML and agent ecosystem

  Agent orchestration     LangGraph or a          Explicit execution
                          lightweight custom      graph and branching
                          orchestrator            

  Message schema          Pydantic + JSON         Structured validation

  Model access            Model APIs or locally   Heterogeneous agents
                          hosted models           

  Experiment tracking     MLflow or structured    Reproducibility
                          JSONL logs              

  Evaluation              EvalPlus and custom QA  Ground-truth assessment
                          evaluators              

  Data analysis           pandas, NumPy, SciPy,   Metrics and statistics
                          scikit-learn            

  Storage                 SQLite initially        Execution traces and
                                                  claim dependencies
  -----------------------------------------------------------------------

Use a custom orchestrator if the framework introduces unnecessary
complexity. AXIOM's contribution is its epistemic communication and
delegation policy, not its choice of orchestration library.

### 14.2 Suggested project structure

``` text
axiom/
│
├── agents/
│   ├── researcher.py
│   ├── reasoner.py
│   └── verifier.py
│
├── epistemic/
│   ├── message_schema.py
│   ├── provenance.py
│   ├── dependencies.py
│   └── uncertainty.py
│
├── policy/
│   ├── accept_verify_escalate.py
│   ├── cost_model.py
│   └── risk_controller.py
│
├── verification/
│   ├── deterministic.py
│   ├── model_verifier.py
│   └── evidence_verifier.py
│
├── benchmarks/
│   ├── humaneval.py
│   ├── mbpp.py
│   ├── hotpotqa.py
│   ├── musique.py
│   └── ambiguity.py
│
├── experiments/
│   ├── study_1_provenance.py
│   ├── study_2_delegation.py
│   ├── study_3_risk_control.py
│   ├── study_4_cost_comparison.py
│   └── study_5_verification.py
│
├── evaluation/
│   ├── calibration.py
│   ├── selective_risk.py
│   ├── metrics.py
│   └── statistical_tests.py
│
├── logs/
├── configs/
├── results/
└── README.md
```

### 14.3 Minimum viable prototype

The first prototype should contain:

-   Two worker agents.
-   One verifier.
-   One orchestrator.
-   Six-field message serialization.
-   Claim-level dependency tracking.
-   A simple uncertainty classifier.
-   Accept, Verify, and Escalate decisions.
-   A complete execution log.
-   A baseline without AXIOM.

Do not begin by implementing every benchmark or advanced calibration
method. First establish that the message contract is correctly recorded
and that the experimental comparisons are fair.

## 15. Research execution timeline

Proposed 24-week plan; adjust according to available compute,
supervision, and research deadlines.

  -----------------------------------------------------------------------
  Period                  Work                    Deliverable
  ----------------------- ----------------------- -----------------------
  Weeks 1--3              Literature review and   Research gap and
                          research gap; verify    literature review
                          papers, code, and       
                          licenses; build         
                          comparison matrix       

  Weeks 4--6              Finalize schema,        Architecture and
                          provenance, execution   protocol specification
                          graph, policy, cost     
                          model, and logging      

  Weeks 7--9              Implement two agents,   Working prototype
                          verifier, message       
                          envelope, baseline, and 
                          reproducibility         

  Weeks 10--12            Run controlled          Provenance evaluation
                          error-injection         results
                          experiments and         
                          provenance ablations    

  Weeks 13--16            Implement delegation    Delegation and
                          policy; test            verification results
                          classification and      
                          verifier independence   

  Weeks 17--19            Freeze policy;          Risk-control evaluation
                          implement calibration   
                          and certification; test 
                          workflow structures     

  Weeks 20--21            Compare against         Comparative results
                          verifier-first systems; 
                          cost sensitivity and    
                          Pareto plots            

  Weeks 22--24            Consolidate results,    Final research report
                          analyze failures,       or paper
                          document limitations,   
                          and write               
  -----------------------------------------------------------------------

This timeline is an execution target, not a guarantee that all five
studies can be completed within six months. If resources are limited,
prioritize Studies 1, 2, 3, and 4; keep the human-ambiguity and
verifier-dependence studies as extensions.

## 16. Expected research contributions

**C1 --- Epistemic interoperability:** A structured communication
contract that allows agents to exchange claims together with evidence,
provenance, and dependencies.

**C2 --- Uncertainty-aware delegation:** A policy that distinguishes
when information should be accepted, independently verified, or
escalated to a human.

**C3 --- Trajectory-level risk control:** An empirical and
methodological investigation of selective-risk certification across
complete multi-agent workflows.

**C4 --- Verification reliability:** An evaluation of correlated
verification failures and false assurance.

**C5 --- Benchmark and evaluation methodology:** A reproducible
evaluation suite that measures selective risk, coverage, communication
overhead, verification cost, and human intervention.

## 17. Risks, limitations, and mitigation

  -----------------------------------------------------------------------
  Research risk           Why it matters          Mitigation
  ----------------------- ----------------------- -----------------------
  Provenance does not     Weakens the core        Test feature ablations
  improve prediction      contribution            early

  Agents misclassify      Produces wrong          Allow unclassified and
  uncertainty             interventions           receiver-audited labels

  Calibration data is     Strict risk targets     Pilot power analysis;
  insufficient            require many accepted   report uncertifiable
                          examples                cases

  Verifiers share blind   False assurance         Test independent and
  spots                                           deterministic methods

  Synthetic failures      Results may not         Include natural
  dominate                generalize              failures and ambiguity

  Envelope overhead is    Reduces                 Compact references and
  excessive               cost-effectiveness      optional fields

  Existing methods        Weakens novelty         Systematic comparison
  overlap substantially                           and revised
                                                  contribution claims

  Distribution shift      Risk target may no      Report shifted results
  breaks calibration      longer hold             separately and
                                                  investigate shift-aware
                                                  methods
  -----------------------------------------------------------------------

## 18. Expected results and interpretation

AXIOM should not be judged only by whether it produces more correct
answers. It should be judged by whether it makes better decisions about
which outputs to trust.

Three possible outcomes are scientifically meaningful:

### Outcome A --- Strong support

Provenance improves error prediction, the action policy improves the
cost--risk trade-off, and risk certification works under its
assumptions.

### Outcome B --- Partial support

Provenance improves prediction but the full delegation policy does not
reduce costs. This may justify a simpler provenance-aware confidence
system rather than the complete AXIOM framework.

### Outcome C --- Negative result

A calibrated confidence model with deterministic verification performs
equally well or better. This would show that the six-field envelope and
uncertainty taxonomy do not justify their overhead in the tested
settings.

A negative result should be reported honestly. It would still provide
useful evidence about the limits of epistemic metadata in multi-agent
systems.

## 19. Falsification criteria

AXIOM's claims will be weakened or rejected if:

1.  Provenance and dependencies provide no measurable improvement over
    calibrated scalar confidence.
2.  Classification and envelope overhead outweigh their reliability
    benefits.
3.  AXIOM fails to outperform verifier-first baselines at matched
    certified selective-risk targets.
4.  Verification does not meaningfully reduce error or produces
    excessive false assurance.
5.  The trajectory-level risk target fails under the assumptions used to
    establish it.
6.  Escalation reduces acceptance coverage without providing sufficient
    improvement in task completion or cost.
7.  The framework works on synthetic ambiguity but fails on naturally
    occurring ambiguous instructions.

## 20. Final research proposal summary

**Title:** AXIOM: Provenance-Aware Epistemic Interoperability for
Risk-Controlled Multi-Agent Delegation

**Problem:** Multi-agent systems cannot reliably interpret the quality
and origin of information exchanged between agents.

**Proposed solution:** A structured epistemic communication contract
combined with uncertainty-aware delegation and trajectory-level
selective-risk control.

**Three decisions:** Accept, Verify, Escalate.

**Five research studies:**

1.  Provenance and dependency-aware uncertainty estimation.
2.  Uncertainty-specific delegation.
3.  Trajectory-level risk control.
4.  Comparison against verifier-first systems.
5.  Correlated verification failure analysis.

**Initial implementation:** Python, two or three agents, one verifier,
HumanEval+, and a calibrated-confidence baseline.

**Research duration:** Approximately 24 weeks.

**Primary success criterion:** Demonstrate a measurable improvement in
the risk--coverage--cost trade-off over strong simpler baselines.

## 21. First implementation milestone

Do not start by implementing the entire AXIOM architecture.

Start with one experiment that can prove or disprove its central
premise:

> Given the exact same agent outputs, does providing the receiving agent
> with evidence provenance and upstream dependency information improve
> its ability to identify incorrect claims compared with providing only
> calibrated confidence?

If the answer is no, there is little reason to build the more
complicated delegation and risk-control system around that information.

If the answer is yes, there is an empirical foundation for the next
stages.

**This experiment should be the first milestone of the thesis.**

## 22. Verified bibliography and reading list

The table below reflects the Weeks 1–3 literature and baseline audit
(peer-reviewed status, canonical identifiers, and public code verified
where available; items still requiring direct page-fetch verification
are marked `[unverified]`). Note: `MARGIN` was dropped after targeted
searches found no matching paper.

  ---------------------------------------------------------------------------
  Research area           Verified reference      Status & Code / Relevance
  ----------------------- ----------------------- ---------------------------
  Uncertainty propagation *SAUP: Situation        **Peer-reviewed (ACL 2025,
                          Awareness Uncertainty   `2025.acl-long.302`)**,
                          Propagation on LLM      `arXiv:2412.01033`; no
                          Agent* (Zhao et al.)    standalone repo found

  Multi-agent uncertainty *PropUQ-MAS* (Liu et    **Peer-reviewed (EMNLP 2026,
                          al., `arXiv:2608.22130`) `2026.emnlp-main.891`)**;
                                                  code:
                                                  `yaokunliu/PropUQ-MAS`
                                                  (primary `B5` baseline)

  Multi-agent uncertainty *UProp* (Duan et al.)   Preprint; code:
                                                  `jinhaoduan/UProp`
                                                  (log-probs required)

  Multi-agent uncertainty *UMAS: System-Level UQ  **Peer-reviewed (NeurIPS)**;
                          for Multi-Agent LLM     Debate/DyLAN UQ
                          Systems*

  Agent uncertainty       *UQ in LLM Agents:      **Peer-reviewed (ACL)**,
  foundations             Foundations, Emerging   `arXiv:2602.05073`; code:
                          Challenges, and         `deeplearning-wisc/agentuq`
                          Opportunities* (Oh et
                          al., 2026)

  Agent uncertainty       *UQ for LLM Agents:     Preprint (`arXiv:2609.07395`)
  taxonomy                Taxonomy, Evaluation    `[unverified venue/repo]`
                          Protocol, Empirical
                          Study* (Lin et al.,
                          2026)

  Multi-agent calibration *Counterfactual Graph   Preprint (`arXiv:2605.30653`);
                          for Multi-Agent LLM     code: `J-Huang01/
                          Calibration* (CAGE-Cal, Communication-Aware-Graph-
                          Huang et al., 2026)     Calibration-for-Multi-Agent-LLMs`

  Agentic provenance      *PROV-AGENT*            **Peer-reviewed (IEEE
                                                  e-Science 2025)**; W3C PROV
                                                  + MCP lineage

  2-way delegation &      *Budgeted Act-or-Defer* Preprint (arXiv) /
  conformal risk control  (Wang et al.);          OpenReview `[unverified IDs]`
                          *ConfAgents*;
                          *ConformalGuard*; *TSC*

  Correlated agent errors *Emergence of Biased    **Peer-reviewed (ICML)**;
                          Consensus in            conformity phase transitions
                          Multi-Agent LLM         & heterogeneity mitigation
                          Debates*

  Statistical risk        *Conformal Risk         **Peer-reviewed (ICLR)**;
  control                 Control* (Angelopoulos  code:
                          et al.)                 `aangelopoulos/conformal-risk`

  Code benchmark          *EvalPlus* (`HumanEval+` **Peer-reviewed (NeurIPS
                          & `MBPP+`, Liu et al.,  2023)**; code:
                          2023)                   `evalplus/evalplus`

  Ambiguity & multi-hop   `AmbigQA`, `HotpotQA`,  Verified NLP benchmarks
  QA benchmarks           `2WikiMultiHopQA`,
                          `MuSiQue`
  ---------------------------------------------------------------------------

### Bibliography verification checklist

Before submitting the proposal:

-   Confirm exact titles and author lists.
-   Confirm publication year and venue, distinguishing preprints from
    accepted papers.
-   Verify DOI, arXiv identifier, or proceedings URL.
-   Read the original paper rather than relying only on summaries.
-   Check whether source code and evaluation data are publicly
    available.
-   Record which baselines can be reproduced and which cannot.
-   Replace any uncertain citation with a verified source or remove it.

------------------------------------------------------------------------

## Central hypothesis of AXIOM

Multi-agent reliability can improve when agents communicate not only
their conclusions and confidence, but also the evidence, provenance,
dependencies, and uncertainty behind those conclusions---and use that
information to decide whether to accept, verify, or escalate.

**The central experiment:** Does this additional epistemic information
provide enough measurable benefit to justify its communication,
verification, and human-intervention costs?

The most important methodological recommendation is to establish whether
provenance and dependency information add value before investing in the
full delegation and risk-control system.