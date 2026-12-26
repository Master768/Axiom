# JobPilot (`Job_hunt`) — Before vs. After AXIOM Middleware Report

Real end-to-end execution across **JobPilot's 5-agent LangGraph pipeline** (`jd_analyst → evidence_judge → strategist → auditor`) using the `Alex Rivera` demonstration resume (`master_resume.yaml`). Zero files inside `C:\Users\Ravin\Desktop\Job_hunt` were modified.

## Summary Table

| Scenario | User Request (short) | Injected Fault? | BEFORE AXIOM Stop | AFTER AXIOM Stop | Upstream Caught? |
|---|---|---|---|---|---|
| `S1_strong_match_ml` | Evaluate and tailor my resume for Data Scientist / ML Engine... | `False` | `evidence_judge` | **`evidence_judge`** | `No` |
| `S2_ambiguous_jd` | Should I apply for this vague posting: 'Tech person needed t... | `False` | `evidence_judge` | **`jd_analyst`** | `Yes` |
| `S3_mismatch_java_k8s` | Check fit for Principal Embedded Rust / Kubernetes Platform ... | `False` | `evidence_judge` | **`evidence_judge`** | `No` |
| `S4_corrupted_upstream_jd_parse` | Tailor my resume for ML Engineer at DataNova (simulate upstr... | `True` | `evidence_judge` | **`jd_analyst`** | `Yes` |

---

## Scenario `S1_strong_match_ml`

**User asked:** *Evaluate and tailor my resume for Data Scientist / ML Engineer at Acme AI (Python, SQL, machine learning, NLP, Docker, FastAPI).*

### BEFORE AXIOM (Raw `JobPilot` `AgentMessage` Handoffs)

| Step | Agent → Recipient | Summary | Payload Keys | Decision | Latency |
|---:|---|---|---|---|---:|
| 1 | `jd_analyst` → `EvidenceJudgeAgent` | Parsed 'Job Description:' (6 must-haves, 0 nice-to-haves, 0 responsibilities). | `parsed_jd` | `PASSED TO NEXT AGENT` | `6.09 ms` |
| 2 | `evidence_judge` → `Supervisor(STOP)` | Evaluated score=24.5/100, verdict='parse suspect', must_have_coverage=0%. | `evaluation` | `verdict=Verdict.PARSE_SUSPECT, score=0.0` | `78.05 ms` |

### AFTER AXIOM (`AxiomGuard` Wrapped + `C3-lite` Wire Envelope)

| Step | Agent | Initial → Final | Accepted? | Upstream Corrupted? | Uncertainty Source | `p_wrong` (init → final) | `C3-lite` / Verbose Tok | Guard Latency |
|---:|---|---|:---:|:---:|---|---:|---:|---:|
| 1 | `jd_analyst` | `Accept` → **`Accept`** | `True` | `False` | `unclassified` | `0.08` → `0.08` | `65` / `200` | `0.141 ms` |
| 2 | `evidence_judge` | `Escalate` → **`Escalate`** | `False` | `False` | `requirement_ambiguity` | `0.80` → `0.80` | `76` / `213` | `0.112 ms` |

---

## Scenario `S2_ambiguous_jd`

**User asked:** *Should I apply for this vague posting: 'Tech person needed to help with stuff at StartupX'?*

### BEFORE AXIOM (Raw `JobPilot` `AgentMessage` Handoffs)

| Step | Agent → Recipient | Summary | Payload Keys | Decision | Latency |
|---:|---|---|---|---|---:|
| 1 | `jd_analyst` → `EvidenceJudgeAgent` | Parsed 'Job Description:' (0 must-haves, 0 nice-to-haves, 0 responsibilities). | `parsed_jd` | `PASSED TO NEXT AGENT` | `3.12 ms` |
| 2 | `evidence_judge` → `Supervisor(STOP)` | Evaluated score=83.8/100, verdict='parse suspect', must_have_coverage=100%. | `evaluation` | `verdict=Verdict.PARSE_SUSPECT, score=0.0` | `66.25 ms` |

### AFTER AXIOM (`AxiomGuard` Wrapped + `C3-lite` Wire Envelope)

| Step | Agent | Initial → Final | Accepted? | Upstream Corrupted? | Uncertainty Source | `p_wrong` (init → final) | `C3-lite` / Verbose Tok | Guard Latency |
|---:|---|---|:---:|:---:|---|---:|---:|---:|
| 1 | `jd_analyst` | `Escalate` → **`Escalate`** | `False` | `False` | `requirement_ambiguity` | `0.75` → `0.75` | `66` / `203` | `0.093 ms` |
| 2 | `evidence_judge` | `Verify` → **`Escalate`** | `False` | `True` | `inherited_uncertainty` | `0.80` → `0.98` | `79` / `213` | `0.197 ms` |

---

## Scenario `S3_mismatch_java_k8s`

**User asked:** *Check fit for Principal Embedded Rust / Kubernetes Platform Architect at FinCore (Java, Spring Boot, Kafka, Kubernetes, Rust, Terraform).*

### BEFORE AXIOM (Raw `JobPilot` `AgentMessage` Handoffs)

| Step | Agent → Recipient | Summary | Payload Keys | Decision | Latency |
|---:|---|---|---|---|---:|
| 1 | `jd_analyst` → `EvidenceJudgeAgent` | Parsed 'Job Description:' (2 must-haves, 0 nice-to-haves, 0 responsibilities). | `parsed_jd` | `PASSED TO NEXT AGENT` | `3.14 ms` |
| 2 | `evidence_judge` → `Supervisor(STOP)` | Evaluated score=18.9/100, verdict='parse suspect', must_have_coverage=0%. | `evaluation` | `verdict=Verdict.PARSE_SUSPECT, score=0.0` | `68.06 ms` |

### AFTER AXIOM (`AxiomGuard` Wrapped + `C3-lite` Wire Envelope)

| Step | Agent | Initial → Final | Accepted? | Upstream Corrupted? | Uncertainty Source | `p_wrong` (init → final) | `C3-lite` / Verbose Tok | Guard Latency |
|---:|---|---|:---:|:---:|---|---:|---:|---:|
| 1 | `jd_analyst` | `Accept` → **`Accept`** | `True` | `False` | `unclassified` | `0.08` → `0.08` | `65` / `201` | `0.104 ms` |
| 2 | `evidence_judge` | `Escalate` → **`Escalate`** | `False` | `False` | `requirement_ambiguity` | `0.80` → `0.80` | `77` / `214` | `0.088 ms` |

---

## Scenario `S4_corrupted_upstream_jd_parse`

**User asked:** *Tailor my resume for ML Engineer at DataNova (simulate upstream jd_analyst dropping required skills / parse corruption).*

### BEFORE AXIOM (Raw `JobPilot` `AgentMessage` Handoffs)

| Step | Agent → Recipient | Summary | Payload Keys | Decision | Latency |
|---:|---|---|---|---|---:|
| 1 | `jd_analyst` → `EvidenceJudgeAgent` | Parsed 'Job Description:' (9 must-haves, 0 nice-to-haves, 0 responsibilities). | `parsed_jd` | `PASSED TO NEXT AGENT` | `2.79 ms` |
| 2 | `evidence_judge` → `Supervisor(STOP)` | Evaluated score=24.7/100, verdict='parse suspect', must_have_coverage=0%. | `evaluation` | `verdict=Verdict.PARSE_SUSPECT, score=0.0` | `67.52 ms` |

### AFTER AXIOM (`AxiomGuard` Wrapped + `C3-lite` Wire Envelope)

| Step | Agent | Initial → Final | Accepted? | Upstream Corrupted? | Uncertainty Source | `p_wrong` (init → final) | `C3-lite` / Verbose Tok | Guard Latency |
|---:|---|---|:---:|:---:|---|---:|---:|---:|
| 1 | `jd_analyst` | `Escalate` → **`Escalate`** | `False` | `False` | `requirement_ambiguity` | `0.75` → `0.75` | `70` / `211` | `0.088 ms` |
| 2 | `evidence_judge` | `Verify` → **`Escalate`** | `False` | `True` | `inherited_uncertainty` | `0.80` → `0.98` | `86` / `224` | `0.159 ms` |
