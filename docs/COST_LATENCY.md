# Cost and latency

What one underwriting case costs and how long it takes, run in real time or through the
Message Batches API, and which to use when.

Every number here comes from one of three places:
- the prices in [`config/models.toml`](../config/models.toml);
- the traces of the live run on 2026-12-04 (`python -m underwriting`, then
  `python scripts/cost_report.py`);
- the Anthropic documentation pages linked under each table.

Where a number is calculated rather than measured, it says so.

## 1. Short answer

A case takes **3.4–7.4 s** and costs **$0.0039–0.0209**: $11.39 per 1,000 cases in real time, or
$5.70 through the Batch API. That is well inside the budget on the normal path, so cost does
not force batch.

**New applications run in real time. Renewals and re-underwriting of the existing book go
through the Batch API.** In both modes, code first skips the calls it can decide itself, which
already cut the cost per case by 29%.

## 2. Prices

Checked on **2026-12-04** against the
[pricing page](https://platform.claude.com/docs/en/about-claude/pricing). The same numbers are
in `config/models.toml`, and a test pins them, so the doc and the code cannot drift apart
without a failing build.

| Model | Used by | Input | Output | Cache read | Batch input | Batch output |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | intake, enrichment (fallback for the others) | $2.00 | $10.00 | $0.10 | $1.00 | $5.00 |
| Claude Opus 5.5 | risk scoring, recommendation (fallback for the others) | $4.00 | $20.00 | $0.20 | $2.00 | $10.00 |
| Claude Haiku 5.5 (not used; see section 11) | — | $0.10 | $0.50 | $0.01 | $0.05 | $0.25 |

All prices are $ per million tokens. Haiku's prices are for prompts up to 100,000 tokens.

## 3. Budget

The lab sets no budget, so these are ours. They are set for an applicant waiting for a quote
on screen.

| Measure | Budget | Measured | Result |
|---|---|---|---|
| Latency per case, normal path | under 30 s | 3.4–7.4 s (mean 5.1 s) | **within**, 4× under at the slowest |
| Cost per case, normal path | at most $0.05 | $0.0039–0.0209 (mean $0.0114) | **within**, the dearest case at 42% |
| Cost per case, with retries and fallback | at most $0.15 | drill run $0.0153; ceiling about **$0.049** (calculated below) | **within** |
| Model calls per case, normal path | at most 4 | 2–4 | **within** |
| Latency per case, failure path | under 30 s | up to 15 min 6 s before escalation (calculated, section 7) | **not within**, by design (see below) |

**The cost ceiling (calculated):**
1. Take the dearest case (C).
2. Run intake and enrichment on their fallback, Opus, which is twice the price of Sonnet.
3. Then rerun every step once with feedback (the gatekeeper allows one rerun):
   `((0.00148 + 0.00220) × 2 + 0.00914 + 0.00805) × 2 = $0.049`.

Timed-out attempts are counted at $0, which assumes the API does not bill a request the client
gave up on. That was not checked (section 13).

**The failure path breaks the latency budget on purpose.** One real timeout already takes 30
or 60 s. A case whose models do not answer is escalated to a human, not approved fast: the
applicant should be told an underwriter will follow up, rather than wait. A wrong approve
costs more than a slow answer (DESIGN.md, Stakes).

## 4. Measured, per case

| Case | Outcome | Model calls | Input tokens | Output tokens | Cost | Wall time |
|---|---|---|---|---|---|---|
| CASE-A | approve (score 0) | 3: risk scoring skipped, no factor applies | 1,714 | 267 | $0.00941 | 4.4 s |
| CASE-B | deny, KO-2 | 2: risk scoring and recommendation skipped, knock-out | 1,066 | 176 | $0.00389 | 3.4 s |
| CASE-C | refer, RF-2 | 4 | 3,209 | 586 | $0.02088 | 7.4 s |
| **Total** | | 9 | 5,989 | 1,029 | **$0.03418** | 15.2 s |

Every step passed the gatekeeper first time: no reruns and no retries.

## 5. Measured, per agent (the three cases together)

| Agent | Model | Calls | Input | Output | Cost | Share of cost | Time | Share of time |
|---|---|---|---|---|---|---|---|---|
| intake | Sonnet 5.5 | 3 | 1,111 | 332 | $0.00555 | 16% | 3.8 s | 25% |
| enrichment | Sonnet 5.5 | 3 | 1,768 | 128 | $0.00482 | 14% | 4.8 s | 32% |
| risk scoring | Opus 5.5 | 1 (A: no factor; B: knocked out) | 1,056 | 246 | $0.00914 | 27% | 2.5 s | 16% |
| recommendation | Opus 5.5 | 2 (B: knock-out, denied in code) | 2,054 | 323 | $0.01467 | **43%** | 4.1 s | 27% |

- **Cost is concentrated.**
  - The 3 Opus calls are **70%** of the cost.
  - Recommendation alone is 43%.
  - Output tokens are 15% of the tokens but **47%** of the cost.
- **Time is spread out.** No agent takes more than a third. Sonnet calls take 1.0–1.7 s, Opus
  calls 1.9–2.5 s, and code-only steps under 1 ms.

Inputs are small, about 2,000 tokens per case. The model never sees the whole form, only the
statement or a view of the facts it needs.

## 6. What changed the cost: calls code makes unnecessary

The first live run scored every case. Case B paid **$0.0136** for an Opus risk score (78% of
its cost), and was then denied by KO-2. KO-2 needs only the DUI count, which enrichment had
already found, so the score could never change B's outcome.

The pipeline now checks knock-outs right after enrichment and skips risk scoring when one fires.
Risk scoring also makes no call when no factor applies, as for case A.

| | Before | After |
|---|---|---|
| CASE-B | $0.01745, 3 calls, 6.5 s | $0.00389, 2 calls, 3.4 s |
| Per 1,000 cases | $16.00 | **$11.39 (−29%)** |

**Deciding in code what does not need a model is the first lever, before choosing how to call
the model.** It costs nothing in latency or accuracy.

## 7. Latency and failure

Measured in the drill (`--simulate-timeout CASE-C`, risk scoring only):

| Run | Risk scoring | Case |
|---|---|---|
| Normal | 1 call on Opus, 2.5 s, $0.00914 | refer, 7.4 s, $0.02088 |
| Opus times out 3×, Sonnet answers | 4 attempts, 3.7 s (1.5 s of it backoff), $0.00391 | **refer**, 8.8 s, $0.01531 |
| Both time out | 4 attempts, 1.5 s of backoff, $0 | **escalated to a human**, 4.9 s, $0.00366 |

These drills ran before the OpenAI last resort was added. With it, `--fallback-down` times out
5 attempts (the last on `gpt-6-sol`, Azure) before escalating; the outcome is the same.

The simulated timeouts fail at once, so the drill measures the path, not the wait. With real
timeouts, the retry settings in `config/models.toml` set the bound (calculated):

| Tier | Agents | Timeout per attempt | Worst case per agent |
|---|---|---|---|
| fast | intake, enrichment | 30 s | 5 × 30 s + 1.5 s = **151.5 s** |
| strong | risk scoring, recommendation | 60 s | 5 × 60 s + 1.5 s = **301.5 s** |

Five attempts: three on the primary, one on the Claude fallback, one on the OpenAI last resort.
**A case waits at most 15 min 6 s before it is escalated, never silently approved.** When a
backup answers, the case finishes with the same outcome.

**The last resort does not raise the cost ceiling:** `gpt-6-sol` on Azure Global Standard costs the same as Sonnet 5.5
($2 / $10), and it only runs after both Claude attempts failed, which are counted at $0.

## 8. Scale and throughput

Measured mean of **5.1 s and $0.0114 per case**, run one case after another:

| Cases | Cost, real time | Cost, Batch API | Time, one after another |
|---|---|---|---|
| 1 | $0.0114 | $0.0057 | 5.1 s |
| 1,000 | $11.39 | $5.70 | 1.4 hours |
| 10,000 | $113.93 | $56.97 | 14.0 hours |
| 100,000 | $1,139 | $570 | 5.8 days |

- **One process, one case at a time**, handles about **5,700 cases in an 8-hour window**.
  - Enough for new applications as they arrive.
  - Not enough for a renewal book of tens of thousands.
- **Two ways to go faster:**
  - **Parallel workers in real time.** About 4 workers would clear 10,000 cases in about 3.5 h.
    This is calculated, not measured: the account's rate limits were not checked, and they
    may cap the speed-up.
  - **The Batch API.** Anthropic runs the requests in parallel, at half the price, with up to
    100,000 requests in one batch. A step's requests for all 10,000 cases go in one batch, so
    the backlog takes 2–4 batches one after another: typically a few hours, at worst ~4 days.

## 9. Real-time or batch

| | Real-time (Messages API) | Batch (Message Batches API) |
|---|---|---|
| Cost per 1,000 cases | **$11.39** | **$5.70** (50% off every token) |
| Time to a decision | **3.4–7.4 s** measured | "most batches finishing in less than 1 hour"; up to **24 hours**, after which a batch expires |
| A case's dependent calls | 2–4 calls back to back | 2–4 **batches** back to back: step *n* + 1 cannot be submitted until step *n*'s results are in |
| Parallelism | ours to build (section 8) | Anthropic's |
| Retry and fallback | `ResilientLLM`, within the 12-minute bound | a failed or expired request returns in the results and goes into the next batch |
| Data retention | standard | stored up to **29 days**; not eligible for zero data retention |

Sources: [Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing),
[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

## 10. Prompt caching: no saving today

Caching starts at **512 tokens** of shared prefix on both models. Each agent's system prompt is
the same for every case, and a test checks that, but every one is below the minimum:

| Agent | System prompt | Estimated tokens |
|---|---|---|
| intake | 977 characters | ~244 |
| enrichment | 882 characters | ~220 |
| risk scoring (with the rulebook) | 1,885 characters | ~470 |
| recommendation | 1,216 characters | ~304 |

The estimate is characters ÷ 4. **No agent's prompt is cached today, so caching saves $0.** It
becomes worth it for risk scoring if the rulebook grows past the minimum. Each later read would
then cost 5% of the input price instead of 100%.

## 11. Levers not yet taken

Each lever changes which model reads a case, so each needs an evaluation on more cases before
it is used.

| Lever | Saving per case | Risk |
|---|---|---|
| **Haiku 5.5 for intake and enrichment** (20× cheaper than Sonnet) | intake and enrichment are 30% of the cost, so about **29%** ($11.39 → ~$8.1 per 1,000) | Low: code reads the form and checks every quote and conflict, so a weaker model's mistakes are rejected, not applied |
| **Sonnet 5.5 for recommendation** on clean, low-band cases | recommendation is 70% of case A's cost; Sonnet would halve it | Higher: a wrong approve is the costliest error |
| **Batch API for non-urgent work** | 50% | Hours of delay; 29-day retention |
| **Prompt caching** | none until a prompt passes 512 tokens | — |

## 12. Conclusion

**Run new applications in real time. Run renewals and re-underwriting of the existing book
through the Batch API.**

- **New applications, real time.**
  - The applicant is waiting for a quote. Real time decides in **3.4–7.4 s**, 4× inside the
    30-second budget.
  - Batch would turn that into 2–4 chained batches: typically hours, and up to days.
  - Batch saves **$0.0057 per application**. At 10,000 applications a month that is **$57**,
    far less than the value of one applicant who goes elsewhere while waiting.
- **Renewals and re-underwriting, batch.** Nobody is waiting, so the 50% discount is pure
  saving.
  - Re-underwriting a book of 100,000 policies costs **$1,139 in real time and $570 in batch**.
  - Batch also removes the need to build parallel workers: one process alone would take 5.8
    days.
  - The 29-day retention of batch inputs must be acceptable to the insurer's data policy. No
    form identifiers reach the model, but the applicant's statement does.
- **Before either: skip calls code can decide.**
  - Knock-outs checked after enrichment, and no risk call when no factor applies, cut the cost
    per case by **29%** with no loss of latency or accuracy.
  - The next lever to evaluate is Haiku 5.5 for intake and enrichment, about 29% more.

## 13. Limits of these numbers

- **Small sample.**
  - Three cases, run once each. No percentiles can be stated.
  - The cases are small and similar; longer statements or more records would cost more.
- **Opus thinking.** Opus 5.5 always thinks (effort medium for risk scoring and
  recommendation), and its thinking is billed as output. A harder case would think, and cost,
  more.
- **Prices.**
  - List prices, on one provider, checked on one day.
  - Haiku's saving (section 11) is calculated from prices, not measured.
- **Simulated timeouts take 0 ms.** Real-timeout latency comes from the settings, not from a
  measurement.
- **Billing for timed-out requests was not checked.** The tracer records a failed attempt at
  $0. If the API bills a request the client gave up on, the retry ceiling in section 3 is
  higher.
- **What the times leave out.** Times cover the four steps only: start-up, loading the config
  and lookups, and writing files are not included.
- **Rate limits were not checked**, so the parallel-worker figure in section 8 is an estimate.
