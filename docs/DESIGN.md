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

Intake takes the application form (`data/applications/CASE-*.json`): `intake_agent(application, *, llm, feedback=())`. The other agents take a view: `<name>_agent(view, *, llm, feedback=())`.

| Agent | Reads | LLM proposes | Code decides |
|---|---|---|---|
| intake | Only the form's free-text `statement`, in `<statement>` tags. No identifier reaches the model. | What the statement mentions (accidents, violations, claims), each with an exact quote; an injection flag | Every fact is read from the form by code; the form is checked against a strict schema; missing fields are listed; each quote must appear in the statement word for word; facts become `self_reported` or `missing` |
| enrichment | Disclosed counts, vehicle, years licensed, plus results of the three lookups (MVR, claims history, VIN) that **code** ran with the licence number and VIN | Which disclosed values the records contradict | Lookup facts are `verified`; conflicts are checked against the actual counts; DUI is classified as major |
| risk_scoring | The rulebook's 9 facts with their statuses (ages computed by code); the factor catalogue. No free text, no identifiers, no dates. | A weight within range for each factor **code** says applies, with cited fact IDs | Which factors apply; weight in range; cites exist; adds a missed factor at its maximum weight; sums the score (capped at 100); assigns the band. **No call** when no factor applies |
| recommendation | Score, band, factors, facts with statuses, conflicts, refer rules that fired, injection flag | A decision and a rationale citing fact and rule IDs | Knock-out and refer rules; a deny must cite a fact; precedence (section 4). **No call** on a knock-out |

**No personal characteristics:** no schema, view or fact has a gender field, so no agent after intake can see one.

## 4. Rules (values in `config/rulebook.toml`)

The factor catalogue, weight ranges and bands (low 0–39, medium 40–69, high 70–100) live in config; code enforces them.

| Rule | Condition | Outcome | LLM called? |
|---|---|---|---|
| KO-1 | Licence suspended or revoked | **deny** | **No** |
| KO-2 | DUI or reckless driving in the last 5 years | **deny** | **No** |
| RF-1 | Licensed under 1 year | refer | Yes |
| RF-2 | Any `conflicting` fact | refer | Yes |
| RF-3 | Injection flag | refer | Yes |
| RF-4 | Missing required field | refer | Yes |
| RF-5 | Band high and LLM proposes approve | refer | Yes |

**Precedence:** a knock-out rule means deny. Otherwise, any refer rule turns an approve into refer. Code never changes a decision to approve.

**Knock-outs first:** KO-1 and KO-2 need only enrichment's facts, so the pipeline checks them before risk scoring. A knocked-out case is not scored and pays for no risk call; this cut case B's cost by 78% (COST_LATENCY.md, section 3).

**Mock applications:** A (40, licensed 22 years, clean, 2021 sedan) → **approve**. B (22, DUI and 2 at-fault claims, sports car) → **deny** via KO-2. C (35, disclosed 0 accidents, 1 at-fault claim on record) → **refer** via RF-2.

## 5. Failure policy: retry, then escalate

| Error | Handling |
|---|---|
| Timeout, 429, 529 overloaded, 5xx, connection | Retry on the primary model with exponential backoff (3 attempts, sleep injected), then **1 attempt on the fallback model**, then **1 attempt on the last resort, `gpt-6-sol` on Azure OpenAI**, then escalate |
| Request rejected (400/401/403/404: our configuration) | No retry; escalate |
| Bad reply (not JSON, wrong shape, out of range, cut off, refused) | Gatekeeper rejects; rerun once with feedback; then escalate |

Attempts, backoff and runs per step are in `config/models.toml [retry]`; code has no default of its own.

**Fallback is cross-tier; the last resort is cross-vendor.**
- Fast falls back to the strong model and strong to the fast model, so the fallback is always a different model.
- When both Claude models fail, which is what an Anthropic-wide outage looks like, one call to our Azure OpenAI deployment is tried before escalating, so an outage does not stop every decision.
- **Data:** in that case the statement and the masked view go to our own Azure subscription (Microsoft as processor), not to a third party's consumer service. Requests are sent with `store=False`, which is fixed in code, not a setting; Azure otherwise keeps response data for 30 days. The insurer's data policy must allow it; if it does not, remove `last_resort` from both tiers and no Azure variables are needed.
- **Azure specifics:** same `openai` SDK and Responses API, pointed at the resource's `/openai/v1/` endpoint, with the deployment name sent as the model. The endpoint is checked at start-up (HTTPS, `/openai/v1` route) and never printed.
- A normal run makes no Azure call; it only checks that the key and endpoint are set.

**Escalation:** a ledger entry, `status = ESCALATED_TO_HUMAN` with `escalation_reason`, `recommendation = None`, and later steps skipped. The CLI prints one line, such as `CASE-B escalated: risk_scoring failed after 5 attempts (3 on <primary>, 1 on <fallback>, 1 on <last resort>)`, and exits **0**. An escalation is a correct, designed outcome; exit code 1 would signal a crash and hide the other cases in a batch. The real failure would be a silent approve.

**Simulation (Part 5):** `python -m underwriting CASE-C --simulate-timeout CASE-C` makes the risk scoring primary model time out for that case only, so the fallback recovers. Adding `--fallback-down` makes the fallback and the last resort time out too, so the case escalates. The fault replaces the model beneath the tracer, so the retries, backoff, fallback, tracing and escalation are the real ones.

## 6. Models (`config/models.toml`)

| Tier | Steps | Primary → fallback → last resort | Effort | Timeout |
|---|---|---|---|---|
| fast | intake, enrichment | `claude-sonnet-5-5` → `claude-opus-5-5` → `gpt-6-sol` (Azure) | low | 30 s |
| strong | risk_scoring, recommendation | `claude-opus-5-5` → `claude-sonnet-5-5` → `gpt-6-sol` (Azure) | medium | 60 s |

Prices per million tokens: Sonnet 5.5 $2.00 in / $10.00 out, Opus 5.5 $4.00 / $20.00, gpt-6-sol on Azure Global Standard $2.00 / $10.00. They are recorded with `checked_on = 2026-12-04` and each provider's pricing page.

**What lives where:**
- **`config/models.toml`:** models, tiers, prices, retry settings, the Azure deployment name, and for each provider the *names* of its variables (`api_key_env`, and for Azure `base_url_env`).
- **`.env`:** the values: both keys and the Azure endpoint. It is git-ignored and never read by anyone but the program.
- **`config/prompts.toml`:** every system prompt and the rerun feedback text. Code builds only each case's data and the tags around it.

**Thinking is set per model:** Sonnet 5.5 runs with thinking off (`between_tools`). Opus 5.5 cannot turn thinking off, so no thinking setting is sent, and its thinking tokens are billed as output. The config is checked when it is loaded, before any case runs. A run fails if:
- an agent has no tier;
- a tier model has no price;
- a tier repeats a model (primary, fallback and last resort must differ);
- a model's provider is not configured;
- the thinking setting is invalid (`disabled` is a 400 on Sonnet 5.5), or set on an OpenAI model;
- the key of any provider a tier uses is missing, or Azure's endpoint is missing or not the `https://…/openai/v1/` route;
- a prompt is missing, or a template lacks its placeholder (`{catalogue}`, `{reasons}`).

Cost per case, real-time against batch, and the conclusion are in [COST_LATENCY.md](COST_LATENCY.md).

| Change | Files touched |
|---|---|
| Model, tier, fallback, last resort, price, timeout, thinking, retries, key variable | 1: `config/models.toml` |
| Prompt wording | 1: `config/prompts.toml` |
| Factor, weight, band, rule threshold | 1: `config/rulebook.toml` |
| New provider | New adapter (as `llm/openai_adapter.py`) + 1 branch in `model_config` + config + dependency |
| Agents, pipeline, gatekeeper | 0 |

## 7. Tracing and audit

- **Ledger** (`runs/`): what the case knows and decided. **Trace** (`traces/`): how the system behaved. Both are git-ignored.
- **One span per LLM attempt** (`case_id, agent, attempt, model, fallback_used, started_at, duration_ms, input, output, input_tokens, output_tokens, cost_usd, status, error_type, error`), **plus one roll-up span per step** (total duration, tokens and cost, **what the step received and what it produced**). The clock is injected.
- **Every step is in the trace, also when no model was called:** a step decided by code alone (case A's score 0, case B's KO-2 deny) shows its input and output; a step that did not run is a `skipped` row with its reason (`knock-out KO-2: denied without a risk score`, or `case escalated at risk_scoring`); an escalated step's output is `ESCALATED_TO_HUMAN: <reason>`.
- **Input is logged with masked identifiers:** name, DOB, licence number, VIN and address are partly masked (`D12*****`), so the trace shows what each agent received without exposing identity.
- `scripts/show_trace.py <case_id>` prints a legible table per case (agent, status, ms, tokens, cost, model or skip reason); `--full` adds what each step received and produced, as indented JSON, and every model attempt. `scripts/cost_report.py` aggregates cost and latency across cases, real time against batch (results and conclusion in COST_LATENCY.md).

## 8. Cost and latency

Measured on the live run of 2026-12-04 (`python -m underwriting`, then `python scripts/cost_report.py`). Prices are from `config/models.toml`, checked the same day against the official pricing page. Full detail, sources and the drill runs are in [COST_LATENCY.md](COST_LATENCY.md).

| Case | Outcome | Model calls | Cost | Wall time |
|---|---|---|---|---|
| A | approve (score 0) | 3: risk scoring skipped, no factor applies | $0.0094 | 4.4 s |
| B | deny, KO-2 | 2: risk scoring and recommendation skipped, knock-out | $0.0039 | 3.4 s |
| C | refer, RF-2 | 4 | $0.0209 | 7.4 s |
| **Per 1,000 cases** | | | **$11.39 real time / $5.70 batch** | |

**Budget** (ours: the lab sets none; set for an applicant waiting on screen):

| Measure | Budget | Measured | Result |
|---|---|---|---|
| Latency per case | under 30 s | 3.4–7.4 s | within |
| Cost per case | at most $0.05 | $0.0039–0.0209 | within |
| Cost with retries and fallback | at most $0.15 | ceiling ≈ $0.049 (calculated) | within |
| Model calls per case | at most 4 | 2–4 | within |
| Latency on the failure path | under 30 s | up to 15 min 6 s | not within, by design: the case escalates to a human |

**Where the cost goes:**
- **Per agent (3 cases):** recommendation 43% of cost / 27% of time, risk scoring 27% / 16%, intake 16% / 25%, enrichment 14% / 32%. Cost is concentrated; time is spread out.
- **Opus:** the 3 Opus calls (risk scoring, recommendation) are **70%** of the cost.
- **Output tokens:** 15% of the tokens but **47%** of the cost.
- **Prompt caching:** saves nothing today. Every system prompt is under the 512-token minimum.

**Skipping calls code can decide was the biggest saving.**
- The first live run scored case B, then denied it by KO-2, so its $0.0136 Opus risk call changed nothing.
- Checking knock-outs right after enrichment cut B by **78%** and the cost per case by **29%** ($16.00 → $11.39 per 1,000), with no change to any decision.

**Latency and failure:**
- A case takes **3.4–7.4 s**: Sonnet calls 1.0–1.7 s, Opus calls 1.9–2.5 s.
- With retries, fallback and last resort, a case waits at most **15 min 6 s** before it is escalated to a human, never approved silently.
- In the drill:
  - when the fallback answered, case C finished in 8.8 s with the same outcome (refer), for $0.015;
  - when both models failed, the case escalated after $0.004.

| | Real time | Batch |
|---|---|---|
| Cost per 1,000 cases | $11.39 | $5.70 (50% off) |
| Time to a decision | 3.4–7.4 s | 2–4 batches one after another, because each step needs the last one's results: typically up to ~4 hours, at worst ~4 days |
| Data retention | standard | up to 29 days; not eligible for zero data retention |

**Scale:** at the mean of 5.1 s and $0.0114 per case, one process running cases one after another takes 1.4 h for 1,000 cases and 14 h for 10,000 (about 5,700 in an 8-hour window). Enough for new applications as they arrive; a renewal book needs parallel workers or the Batch API, which runs requests in parallel for us.

**Decision:**
- **New applications run in real time.** The applicant is waiting for a quote. Batch would save $0.0057 per application ($57 a month at 10,000 applications) and turn seconds into hours.
- **Renewals and re-underwriting of the existing book run through the Batch API.** Nobody is waiting, so the 50% discount is pure saving: $1,139 against $570 for 100,000 policies.
- **In both modes, code decides first what needs no model.**
- **Next levers, each needing an evaluation before use:**
  - **Haiku 5.5 for intake and enrichment** (20× cheaper than Sonnet): about **29%** less per case. Low risk, because code checks every quote and conflict they propose.
  - **Sonnet 5.5 for recommendation** on clean, low-band cases (70% of case A's cost). Higher risk, because a wrong approve is the costliest error (section 1).

These numbers come from three cases run once, with simulated timeouts and unchecked rate limits; see "Limits of these numbers" in [COST_LATENCY.md](COST_LATENCY.md#13-limits-of-these-numbers).
