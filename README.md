<div align="center">

# AXIOM

**Provenance-Aware Epistemic Interoperability for Risk-Controlled Multi-Agent Delegation**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-23%2F23%20passing-2ea44f?logo=pytest&logoColor=white)](tests/)
[![Paper](https://img.shields.io/badge/Paper-IEEE%20A4%20(7%20pages)-00629B?logo=ieee&logoColor=white)](paper/axiom_ieee.pdf)
[![Studies](https://img.shields.io/badge/Studies-1--5%20Complete-6f42c1)](#empirical-results-summary)

*Middleware for structured agent-to-agent handoffs, source-aware routing (`Accept` / `Verify` / `Escalate`), finite-sample risk certification, and verifier-independence testing.*

[**Read the Paper (PDF)**](paper/axiom_ieee.pdf) · [**Full Empirical Report**](docs/AXIOM_Empirical_Report.md) · [**Research Proposal**](AXIOM_Detailed_Research_Proposal.md) · [**Reproduce Results**](#reproducibility)

</div>

---

## Why AXIOM?

When LLM agents pass work down a pipeline (`Agent A → Agent B → Receiver`), plain text and a scalar confidence number hide *why* an answer might be wrong:

- Missing evidence?
- Weak reasoning?
- A corrupted upstream claim inherited from an earlier agent?
- An ambiguous user question?

Because models often sound confident even when mistaken, downstream agents accept flawed handoffs without checking them. **AXIOM** replaces plain-text handoffs with a **six-field epistemic contract** (`Claim`, `Confidence`, `Evidence`, `Provenance`, `Dependencies`, `Uncertainty`), applies **bounded receiver auditing**, and selects one of three cost-sensitive actions:

```mermaid
flowchart LR
    A["Agent A<br/>(Extract / Plan)"] --> B["Agent B<br/>(Reason / Solve)"]
    B --> FT["Immutable FrozenTrace<br/>(6-Field AXIOM Contract)"]
    FT --> R["Receiver Scorer<br/>(Risk + Uncertainty Source)"]
    R --> AC["Accept<br/>(Low Risk)"]
    R --> VR["Verify<br/>(Retrieve / Test / Repair)"]
    R --> ES["Escalate<br/>(Human Clarification)"]
```

---

## Empirical Results Summary

All experiments use a **two-stage confounder-free replay protocol** (Stage 1 captures immutable traces once with ground truth withheld; Stage 2 replays conditions in isolation with shuffled opaque IDs).

### Study 1 — Does the AXIOM Contract Improve Error Detection?

| Benchmark | `C0` Claim Only | `C1` + Confidence | `C2` + Evidence | **`C3` Full AXIOM** | Metric |
|---|---:|---:|---:|---:|---|
| **HotpotQA** ($n=200$, EM) | `0.5915` | `0.6015` | `0.8105` | **`0.8937`** | AUROC (`p < 0.0001` vs `C1`/`C2`) |
| **HotpotQA** ($n=200$, Token-F1 `< 0.5`) | `0.6198` | `0.6334` | `0.8618` | **`0.9579`** | AUROC (18/28 partial spans recovered) |
| **HumanEval+** ($n=100$, Python) | `0.9805` | `0.9783` | **`1.0000`** | **`1.0000`** | AUROC (unit tests dominate detection) |

> On `corrupt_upstream_claim` faults in HotpotQA, `C2` predicted only `0.0872` error probability while **`C3` flagged `0.5124`**. On HumanEval+, deterministic unit tests in `C2` already saturate detection at `1.0000`.

### Study 2 & Extensions — Source-Aware Routing, Code Repair, and Ambiguity Clarification

- **HotpotQA (`axiom_full`, Track A):** Cuts selective risk **`0.5975 → 0.2686`**, doubles end-to-end correctness **`0.320 → 0.640`**, cuts human escalations **`−65%`** vs. `axiom_no_source` (`0.360 → 0.125`), and achieves the lowest total loss + cost (**`8.4857`**).
- **HumanEval+ with Test-Driven Code Repair:** Failing `base_input` traces repaired **42 / 53 (`79.2%`)** against hidden `plus_input` tests, flipping `axiom_full` to **`0.810` coverage**, **`0.790` end-to-end pass**, and lowest total cost (**`3.6313`** vs. `3.8153` `verifier_first` and `5.9063` `axiom_no_source`).
- **AmbigQA Track B (`n = 40` real validation queries):** Ambiguity detection reached $F_1 = 0.5714$. `axiom_track_b` matched `always_escalate` peak accuracy (`0.400`) with **`45%` fewer human escalations** (`0.550` vs. `1.000`), and outperformed `always_escalate` under a 30% noisy oracle (`0.325` vs. `0.275`).

### Study 3 — Exact Clopper–Pearson Risk Certification ($\delta = 0.05$)

| Dataset / Method | Target $\alpha$ | Certified? | $\tau$ | Cal. UCB | Held-Out Test Risk | Coverage |
|---|---:|:---:|---:|---:|---:|---:|
| HotpotQA `C1` / `C2` (50/50) | `0.40` | No (abstain) | — | `0.642` / `0.437` | — | `0.000` |
| HotpotQA **`C3`** (50/50) | `0.40` | **Yes** | `0.30` | `0.357` | **`0.302`** | `0.430` |
| **HumanEval+ w/ repair** (`axiom_full`) | **`0.10`** | **Yes** | `0.90` | `0.074` | **`0.048`** | **`0.840`** |
| **HotpotQA `N=300` unpaired** (Token-F1) | `0.05`–`0.10` | No (abstain) | — | `0.119` | — | `0.000` |
| **HotpotQA `N=300` unpaired** (Token-F1) | **`0.15`** | **Yes** | `0.15` | `0.146` | **`0.084`** | **`0.892`** |

> **Distribution-shift check:** Calibrating `C3` on clean HotpotQA traces alone collapses under fault injection (`test risk = 1.000` vs. target `0.40`). Calibrating across clean + 3 fault modes safely refuses all 25 unseen `corrupt_upstream_claim` items (`coverage = 0.000`).

### Study 4 — AXIOM vs. Selective Verifier-First (`B4`) Cost Crossover

- **HotpotQA (no deterministic tests):** `axiom_full` beats selective `B4` across **every** verification cost $w_v \in \{0.5, 1.0, 2.0, 4.0, 8.0\}$ by **−4.73 to −5.78** total loss + cost.
- **HumanEval+ with repair:** selective `B4` (verifying only the `51%` `C1`-uncertain items) edges out `axiom_full` when repair is cheap ($w_v \le 4.0$), and **`axiom_full` crosses over at $w_v = 8.0$** (`6.160` vs. `6.310`).

### Study 5 — Verifier Independence Across 3 Vendor Families

Evaluated on **50 stratified natural HotpotQA tasks** (all `28` natural `Agent B` EM errors + `22` random correct items, strictly blind / ground-truth-free):

| Verifier Regime | Vendor / Tier | Pass | EM $R_v \downarrow$ | EM False Appr. ↓ | EM Fixed | EM $\phi$ | **F1 Fixed** | **F1 $\phi \downarrow$** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `V1` Self (anchored) | Google `flash` | `0.92` | `0.543` | `0.893` | `0/28` | `+1.000` | `0/10` | `+1.000` |
| `V2` Blind | Google `flash` | `0.90` | `0.556` | `0.893` | `0/28` | `+1.000` | `0/10` | `+1.000` |
| `V3` Blind | Google `pro` | `0.82` | **`0.439`** | **`0.714`** | `3/28` | `+0.886` | `3/10` | `+0.677` |
| `V4` Blind | Google `flash_lite` | `1.00` | `0.760` | `1.000` | `2/28` | `+0.445` | `3/10` | `+0.102` |
| `V6` Blind | OpenAI `gpt-oss-120b` (Groq) | `0.98` | `0.551` | `0.964` | `3/28` | `+0.756` | `2/10` | `+0.750` |
| `V7` Blind | Alibaba `qwen3.8-27b` (Groq) | `0.98` | `0.510` | `0.964` | **`5/28`** | **`+0.681`** | `2/10` | `+0.616` |
| **`V9` Blind** | **Codex `gpt-tera-5.6`** | `0.96` | `0.500` | `0.929` | `4/28` | `+0.761` | **`4/10`** | **`+0.500`** |
| `V8` 2-of-3 Consensus | `pro + gpt-oss + qwen3.8` | `0.94` | `0.511` | `0.893` | — | — | — | — |
| `V5` Det. Python (HE+ nat.) | Deterministic unit tests | `0.94` | **`0.021`** | **`0.250`** | — | — | — | — |

> **Key takeaway:** Same-model verification is not independent (`phi = +1.000`, `0` errors fixed). Cross-vendor models reduce error correlation sharply (`+0.500` under Token-F1 for `V9`), yet raw self-reported confidence remains overconfident (`92.9%–96.4%` EM false approval) without calibration. Deterministic unit tests remain safest (`R_v = 0.021`).

---

## Token Economics (Overhead vs. Net Savings)

- **Per-message overhead:** `C3` averages `271.7` tokens vs. `50.6` for `C1` (`+221.1` tokens) on short HotpotQA answers (`+95.9%` vs. `C0` on longer HumanEval+ code).
- **Break-even rule:** A full HotpotQA verification re-read costs `~1,195` tokens (`~1,145` prompt + `50` output). AXIOM breaks even once it skips **`18.5%`** of verifications (`221.1 / 1,195`).
- **End-to-end net savings (at matched `26.9%` risk):**
  - `verifier_all` (`100%` verify): **`1,245.6` tok/task**
  - `axiom_full` (`49.5%` verify, Study 2): **`863.2` tok/task (`−30.7%` saved)**
  - `axiom_full` (`15%` verify, clean `N=300` workload): **`450.9` tok/task (`−63.8%` saved)**

---

## Repository Structure

```text
Axiom/
├── paper/
│   ├── axiom_ieee.tex                  # Complete 7-page IEEE A4 LaTeX manuscript
│   └── axiom_ieee.pdf                  # Compiled PDF (0 errors, 0 Overfull \hbox)
├── src/axiom/                          # Core Python package (Pydantic schemas, policy, metrics, risk control)
├── experiments/                        # Reproducible scripts for Studies 1–5 & Token-F1
├── tests/                              # Automated pytest, anti-leakage & shift-detector suite (16/16 passing)
├── data/                               # Benchmark datasets (HotpotQA 20/100/300, HumanEval+ 50, AmbigQA 40)
├── results/                            # Saved traces, predictions, and summary JSON artifacts
├── docs/                               # Empirical report (Studies 1–5), solution design, and literature audit
├── AXIOM_Detailed_Research_Proposal.md # Full formal research proposal
├── pyproject.toml                      # uv / Python project configuration
└── uv.lock
```

---

## Production Middleware Quickstart (`AxiomGuard`)

Drop AXIOM into any Python multi-agent pipeline with compact **`C3-lite`** wire envelopes (`-83%` tokens vs. verbose JSON in the quickstart demo), risk presets (`strict` / `balanced` / `cheap`), deterministic-first validators, automatic upstream dependency propagation, a KS+PSI drift circuit breaker, and thread-safe JSONL audit logging:

```python
from axiom.middleware import AxiomGuard, DeterministicValidator, ValidatorChain, axiom_guard

guard = AxiomGuard(
    profile="balanced",
    verifiers=ValidatorChain(
        deterministic=[
            DeterministicValidator(
                name="non_empty_and_clean_deps",
                check_fn=lambda msg, _ctx: (
                    bool(msg.claim.content.strip())
                    and msg.dependencies.dependency_status != "corrupted_upstream",
                    "non-empty & clean upstream required",
                ),
            )
        ]
    ),
    audit_log_path="logs/axiom_audit.jsonl",
)

@axiom_guard(guard)
def my_agent_step(...):
    return epistemic_message  # EpistemicMessage
```

Run the full runnable demo:

```powershell
uv run python examples/quickstart_middleware.py
```

**Zero-dependency adapters included** (`src/axiom/middleware/adapters.py`):
- **LangGraph / state-dict node:** `guard_node(guard)`
- **MCP tool interceptor:** `@guard_mcp_tool(guard)`
- **HTTP JSON gateway & CLI:** `uv run axiom-guard --profile balanced --port 8080` (`GET /health`, `POST /v1/guard/check`, `POST /v1/guard/mark-failed`, `POST /v1/guard/reset`)

---

## Reproducibility

```powershell
# 1. Run automated unit, integration, anti-leakage & shift-detector tests (16/16 passing)
uv run pytest -v

# 2. Re-compute all empirical summaries from saved artifacts (no API keys required)
uv run python experiments/eval_study2_hotpotqa.py
uv run python -m experiments.eval_humaneval_plus
uv run python -m experiments.eval_humaneval_study1_and_2
uv run python -m experiments.eval_study3
uv run python -m experiments.eval_study3_n300
uv run python -m experiments.eval_study4
uv run python -m experiments.eval_study5
uv run python -m experiments.eval_study5_cross_vendor
uv run python -m experiments.eval_study5_v9_codex
uv run python -m experiments.eval_hotpotqa_token_f1

# 3. Compile the IEEE A4 paper (requires MiKTeX / TeX Live with IEEEtran)
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/axiom_ieee.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/axiom_ieee.tex
```

---

## Honest Limitations

1. Initial Studies 1–3 used one model family; full end-to-end heterogeneous pipelines and live `PropUQ-MAS` (`B5`) API comparisons remain future work.
2. On injected HotpotQA traces, explicit `proposed_source` metadata helped `C3` significantly; unflagged silent natural errors tied with `C2`.
3. Per-message JSON envelope overhead is high on very short answers and pays off net only when replacing unconditional verification (`>18.5%` skipped) or human escalation.
4. No API keys are stored in this repository (`api_keys.txt` is strictly gitignored).

---

## Author & Citation

**Ravindran**  
Department of Mathematics, Vellore Institute of Technology, Chennai, India  
Email: `ravindran2025@vitstudent.ac.in`

```bibtex
@misc{ravindran2026axiom,
  author       = {Ravindran},
  title        = {AXIOM: Provenance-Aware Epistemic Interoperability for Risk-Controlled Multi-Agent Delegation},
  year         = {2026},
  howpublished = {GitHub repository: https://github.com/Master768/Axiom}
}
```
