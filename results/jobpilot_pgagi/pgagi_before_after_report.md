# PGAGI Live Subagent Test — JobPilot Before vs. After AXIOM

**User asked:** Evaluate and tailor resume for **PGAGI — AI Backend Engineer** (*2–3 years backend, Python, FastAPI/Flask/Django, REST, LLMs, RAG, vector DBs, PostgreSQL/MongoDB/Redis, async, Git/Docker/CI/CD, cloud, **6–8 LPA***) — **which contains a real contradiction** (*"We are seeking enthusiastic interns"* vs. *"AI Backend Engineer with 2–3 years of experience"*).

**Candidate:** `Alex Rivera` demo resume (`master_resume.yaml`, zero files modified inside `C:\Users\Ravin\Desktop\Job_hunt`).

## Headline Comparison

| Metric | BEFORE AXIOM (Raw `JobPilot`) | AFTER AXIOM (`AxiomGuard` v0.2.0) |
|---|---|---|
| **Final Outcome** | **`export_blocked = False` (Approved for PDF!)** | **`Escalate` (Human must clarify intern vs. 2–3 YoE!)** |
| **Did `auditor` (`0.98` conf.) override the upstream ambiguity?** | **Yes — silently approved** | **No — AXIOM tracked `pgagi:jd_analyst` failure all the way to Step 4** |
| **Total `C3-lite` vs. Verbose Envelope Tokens** | N/A (unstructured `AgentMessage`) | `451` vs. `1040` tok (**−56.6%**) |
| **Total AXIOM Middleware Latency** | `0 ms` | **`1.053 ms`** |

---

## Step-by-Step: BEFORE AXIOM (Raw `JobPilot` `AgentMessage` Handoffs)

| Step | Agent → Recipient | Agent Output Summary | Raw Conf. | Decision |
|---:|---|---|---:|---|
| 1 | `jd_analyst` → `EvidenceJudgeAgent` | PGAGI is hiring an AI Backend Engineer (2-3 years experience, 6-8 LPA) focused on Python, REST APIs, databases, LLMs, and RAG pipelines, though the JD contains a conflicting 'interns' statement and omits location and employment-type details. | `0.72` | `PASSED TO NEXT AGENT` |
| 2 | `evidence_judge` → `ResumeStrategistAgent` | Alex Rivera covers 7 of 8 must-have technical skills (87.5%) via strong RAG, LLM, and FastAPI projects, but scores 66.04 (tailor_first) due to lacking the required 2-3 years of backend experience and missing async, Docker, CI/CD, and cloud evidence. | `0.70` | `verdict=tailor_first, score=66.04` |
| 3 | `strategist` → `FactCheckAuditorAgent` | Selected 3 projects (personal_rag, jobpilot, aria), 20 verified skills, and 9 <=150-char XYZ bullets strictly grounded in master_resume.yaml while omitting 10 unbacked JD requirements. | `0.70` | `PASSED TO NEXT AGENT` |
| 4 | `auditor` → `PackagerOutreachAgent` | Verified all 20 selected skills and all 9 tailored bullets against master_resume.yaml with zero fabricated claims, metric inflation, or meaning drift. | `0.98` | `export_blocked=False (APPROVED FOR PDF!)` |

---

## Step-by-Step: AFTER AXIOM (`AxiomGuard` Wrapping the Exact Same Outputs)

| Step | Agent | Initial → Final | Accepted? | Upstream Corrupted? | Uncertainty Source | `p_wrong` | `C3-lite` / Verbose | Latency |
|---:|---|---|:---:|:---:|---|---:|---:|---:|
| 1 | `jd_analyst` | `Escalate` → **`Escalate`** | `False` | `False` | `requirement_ambiguity` | `0.60` → `0.60` | `111` / `263` | `0.165 ms` |
| 2 | `evidence_judge` | `Verify` → **`Escalate`** | `False` | `True` | `inherited_uncertainty` | `0.55` → `0.98` | `129` / `277` | `0.373 ms` |
| 3 | `strategist` | `Verify` → **`Escalate`** | `False` | `True` | `inherited_uncertainty` | `0.55` → `0.98` | `110` / `257` | `0.265 ms` |
| 4 | `auditor` | `Verify` → **`Escalate`** | `False` | `True` | `inherited_uncertainty` | `0.55` → `0.98` | `101` / `243` | `0.250 ms` |

---

## Key Ambiguities Caught by Agent 1 (`JDAnalystAgent`)

- Direct seniority/role contradiction: the 'About PGAGI' paragraph states 'We are seeking enthusiastic interns', whereas the qualifications and role description specify an 'AI Backend Engineer with 2-3 years of experience' at 6-8 LPA.
- No standalone job title header or employment type (full-time vs. internship) is stated; 'AI Backend Engineer' is extracted from the body text.
- The JD does not separate required (must-have) from preferred (nice-to-have) qualifications; softer phrases ('Familiarity with', 'Understanding of', 'Knowledge of') were used to infer nice-to-have items.
- Critical logistical details are omitted: work location, remote/hybrid/onsite expectations, and explicit currency/basis for '6-8 LPA'.
- Multiple technology stacks are listed as broad alternatives ('FastAPI, Flask, or Django', 'PostgreSQL, MongoDB, Redis, or similar', 'AWS, Azure, or GCP') without identifying the primary production stack.

## Match & Tailoring Details (Agents 2–4)

- **`EvidenceJudgeAgent`:** Score **`66.04/100`**, Verdict **`tailor_first`**, Must-have coverage **`87.5%`**, Missing: `['Backend development (2-3 years experience)']`.
- **`ResumeStrategistAgent`:** Selected `['personal_rag', 'jobpilot', 'aria']` (`20` verified skills, `9` XYZ bullets, `10` excluded gaps).
- **`FactCheckAuditorAgent`:** `export_blocked = False`, `9` bullets verified, flagged bullets: `[]`, flagged skills: `[]`, raw confidence: **`0.98`** (`uncertainty_source = none`).
