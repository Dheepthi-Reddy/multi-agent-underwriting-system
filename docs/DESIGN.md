# Car Insurance Underwriting Pipeline: Design

The pipeline reads a private passenger car insurance application and recommends **approve**, **deny** or **refer** to a human underwriter. All rules, weights and data are invented for a training lab and are not real underwriting guidance.

## 1. Stakes

| Error | Who pays | Design consequence |
|---|---|---|
| Wrong approve | Insurer: underpriced risk, hard to undo once bound | Code never changes a decision *to* approve |
| Wrong deny | Applicant loses cover; insurer faces adverse-action exposure | A deny must cite rule IDs and fact IDs |
| Wrong refer | Underwriter time | Acceptable cost of caution |

**Refer is the safe default.** When the system is unsure, it refers or escalates. It never approves silently.

## 2. Architecture

A **fixed prompt-chaining workflow** (Anthropic, "Building Effective Agents"), not an autonomous agent. The four steps and their order are known in advance and must be auditable, so a model choosing its own path would add variance with no benefit. The gatekeeper is the programmatic gate between steps that the pattern describes.

## 3. State and memory design

**Decision: a shared case record, with two constraints borrowed from message passing.**

1. **Agents never write to the record.** Each returns a *proposal*. The **gatekeeper** validates it and appends it to an **append-only ledger**, and the `CaseRecord` is rebuilt from the ledger.
2. **Agents never read the whole record.** Each receives a **view** containing only the fields it declares.

**Why not message passing:** recommendation needs facts from intake and enrichment (for example a disclosure conflict), not just the risk score, so every agent in between would have to forward data it doesn't use. A failed step also needs a place to be recorded; with message passing it has no output to hand on.

**Why not a plain shared dictionary:** shared state is simpler but riskier, because any agent can read or write anything. The two constraints remove that risk.

| Risk | How the design handles it |
|---|---|
| An agent writes something it shouldn't | Agents can't write; the gatekeeper accepts only the section an agent owns |
| An agent reads something it shouldn't | Views expose declared fields only; no view after intake contains identifiers |
| Stale data | Steps run in a fixed order; each view is built when its step starts |
| Context bleed between cases | A new ledger and record per case; no module-level state (tested with two cases back to back) |
| Unbounded growth | State lives for one case; views pass facts, not transcripts |

**Cost of this choice:** more parts than a dictionary, and a new agent needs a declared view and an owned section. Message passing would be better if the steps were independent services run by different teams.

**Inherited mistakes:**
- Every fact carries a **source** and a **status**: `verified`, `self_reported`, `conflicting` or `missing`.
- The gatekeeper **rejects** proposals that fail schema, range, enum or cross-field checks (pydantic models), or that cite unknown fact IDs. Rejections are logged in the ledger and never applied.
- Anything computable is computed in code: age, vehicle age, counts, score sum, band.
- A rejected agent **reruns once** with the reasons as `feedback`. A second rejection fails the step, and the case is escalated to a human.

**Memory scope:** short-term only. The ledger lives for one case and is written to `runs/<case_id>.jsonl`, which is enough to audit or resume a case. No long-term memory is needed for the lab.

### Agents

The intake signature is the one the lab gives: `intake_agent(raw_application, *, llm, feedback=())`. The other agents take a view: `<name>_agent(view, *, llm, feedback=())`.

| Agent | Reads | LLM proposes | Code decides |
|---|---|---|---|
| intake | The raw application, including free text | Applicant, licence, vehicle, mileage, use, disclosed accidents and violations, coverage; missing fields; an injection flag | Schema and cross-field checks; computes age; facts become `self_reported` or `missing` |
| enrichment | Disclosed counts, vehicle, years licensed, plus results of the three lookups (MVR, claims history, VIN) that **code** ran with the licence number and VIN | Which disclosed values the records contradict | Lookup facts are `verified`; conflicts are checked against the actual counts; DUI is classified as major |
| risk_scoring | Facts with their statuses; the factor catalogue. No free text, no identifiers. | Factors, each with a weight and cited fact IDs | Weight in its allowed range; facts exist; sums the score; assigns the band |
| recommendation | Score, band, fired rules, factors, conflicts, flags | A decision and a rationale citing rule and fact IDs | Knock-out and refer rules; precedence (section 4) |

**No personal characteristics:** no schema, view or fact has a gender field, so no agent after intake can see one.

## 4. Rules (values in `config/rulebook.toml`)

The factor catalogue, weight ranges and bands (low 0–39, medium 40–69, high 70–100) live in config; code enforces them.

| Rule | Condition | Outcome | LLM called? |
|---|---|---|---|
| KO-1 | Licence suspended or revoked | **deny**, `LICENSE_SUSPENDED` | **No** |
| RF-1 | Licensed under 1 year | refer | Yes |
| RF-2 | Any `conflicting` fact | refer | Yes |
| RF-3 | Injection flag | refer | Yes |
| RF-4 | Missing required field | refer | Yes |
| RF-5 | Band high and LLM proposes approve | refer | Yes |

**Precedence:** a knock-out rule means deny. Otherwise, any refer rule turns an approve into refer. Code never changes a decision to approve.

**Mock applications:** A (40, licensed 22 years, clean, 2021 sedan) → **approve**. B (22, DUI and 2 at-fault claims, sports car) → **deny**. C (35, disclosed 0 accidents, 1 at-fault claim on record) → **refer** via RF-2.

## 5. Failure policy: retry, then escalate

| Error | Handling |
|---|---|
| Timeout, 429, 529 overloaded, 5xx, connection | Retry on the primary model with exponential backoff (3 attempts, sleep injected), then **1 attempt on the fallback model**, then escalate |
| Request rejected (400/401/403/404: our configuration) | No retry; escalate |
| Bad reply (not JSON, wrong shape, out of range) | Gatekeeper rejects; rerun once with feedback; then escalate |

**Fallback is same-provider and cross-tier:** fast falls back to the strong model and strong to the fast model, so the fallback is always a different model. No second vendor is involved, so applicant data goes to one processor only.

**Escalation:** a ledger entry, `status = ESCALATED_TO_HUMAN` with `escalation_reason`, `recommendation = None`, and later steps skipped. The CLI prints one line, such as `CASE-B escalated: risk_scoring failed after 4 attempts (3 on <primary>, 1 on <fallback>)`, and exits **0**. An escalation is a correct, designed outcome; exit code 1 would signal a crash and hide the other cases in a batch. The real failure would be a silent approve.

**Simulation (Part 5):** `--simulate-timeout CASE-ID` makes the `risk_scoring` call time out for that case only. Two runs: one where the fallback recovers, and one where every attempt fails and the case escalates.

## 6. Models (`config/models.toml`)

| Tier | Steps | Model | Price per MTok (in / out) |
|---|---|---|---|
| fast | intake, enrichment | `claude-sonnet-5-5` | $2.00 / $10.00 |
| strong | risk_scoring, recommendation | `claude-opus-5-5` | $4.00 / $20.00 |

Prices are recorded with `checked_on = 2026-12-03` and the source URL of the official pricing page. **Thinking is set explicitly per tier:** Sonnet 5.5 runs with thinking off (`between_tools`) at effort `low`. Opus 5.5 cannot turn thinking off, so it runs adaptive thinking at effort `low`, and its thinking tokens are billed as output. Config is validated at startup: an invalid thinking setting for a model, a missing key or an unknown provider fails before any case runs.

| Change | Files touched |
|---|---|
| Model, tier, fallback, price, timeout, thinking | 1: `config/models.toml` |
| Factor, weight, band, rule threshold | 1: `config/rulebook.toml` |
| New provider | New adapter + 1 import line + config + dependency |
| Agents, pipeline, gatekeeper | 0 |

## 7. Tracing and audit

- **Ledger** (`runs/`): what the case knows and decided. **Trace** (`traces/`): how the system behaved. Both are git-ignored.
- **One span per LLM attempt** (`case_id, agent, attempt, model, fallback_used, started_at, duration_ms, input, output, input_tokens, output_tokens, cost_usd, status, error_type, error`), **plus one roll-up span per agent** (total duration, tokens and cost). The clock is injected.
- **Input is logged with masked identifiers:** name, DOB, licence number, VIN and address are partly masked (`D12*****`), so the trace shows what each agent received without exposing identity.
- `scripts/show_trace.py <case_id>` prints a legible table per case (agent, status, ms, tokens, cost). `scripts/cost_report.py` aggregates cost and latency across cases for Part 4.
