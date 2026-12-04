# Cost and latency

What one underwriting case costs and how long it takes, run in real time or through the
Message Batches API, and which to use when.

Every number here comes from one of three places: the prices in
[`config/models.toml`](../config/models.toml), the token counts the tracer records per call,
or the Anthropic documentation pages linked under each table. Where a number is not measured
yet, it says so. It does not guess.

## 1. Prices

Checked on **2026-12-04** against the
[pricing page](https://platform.claude.com/docs/en/about-claude/pricing). The same numbers are
in `config/models.toml`, and a test pins them, so the doc and the code cannot drift apart
without a failing build.

| Model | Used by | Input | Output | Cache write (5 min) | Cache read | Batch input | Batch output |
|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | intake, enrichment (fallback for the others) | $2.00 | $10.00 | $2.50 | $0.10 | $1.00 | $5.00 |
| Claude Opus 5.5 | risk scoring, recommendation (fallback for the others) | $4.00 | $20.00 | $5.00 | $0.20 | $2.00 | $10.00 |

All prices are $ per million tokens. Output costs 5× input on both models, so **output tokens
drive the bill** even when they are a small share of the tokens. Opus 5.5 always thinks,
and its thinking is billed as output.

## 2. Measured so far: intake

The first live run (`python scripts/try_intake.py`) used Sonnet 5.5, thinking off, effort
low. No retries and no fallback.

| Case | Input tokens | Output tokens | Cost | Of which output | Wall time |
|---|---|---|---|---|---|
| CASE-A | 586 | 156 | $0.00273 | 57% | 1.4 s |
| CASE-B | 627 | 162 | $0.00287 | 56% | 2.1 s |
| CASE-C | 582 | 156 | $0.00272 | 57% | 1.7 s |
| **Total** | 1,795 | 474 | **$0.00833** | 57% | 5.2 s |

Output is 21% of the tokens but 57% of the cost. Intake costs **$2.78 per 1,000
applications** in real time, or **$1.39** through the Batch API.

## 3. Per case: to be measured

Each case makes four calls in a fixed order. Each call needs the one before it.

| Agent | Model | Input tokens | Output tokens | Cost | Wall time |
|---|---|---|---|---|---|
| intake | Sonnet 5.5 | ~600 (measured) | ~160 (measured) | ~$0.0028 | ~1.7 s |
| enrichment | Sonnet 5.5 | stage 9 | stage 9 | stage 9 | stage 9 |
| risk scoring | Opus 5.5 | stage 9 | stage 9 | stage 9 | stage 9 |
| recommendation | Opus 5.5 | stage 9 | stage 9 | stage 9 | stage 9 |
| **Case** | | | | **stage 9** | **stage 9** |

Stage 9 runs A, B and C through the whole pipeline. `scripts/cost_report.py` will then fill
this table from `traces/*.jsonl`, not by hand.

## 4. Latency budget from the config

The retry settings set an upper bound on how long a case can wait before it is escalated.
It comes from `config/models.toml` and `ResilientLLM`: 3 primary attempts, with 0.5 s then
1.0 s of backoff between them, then 1 fallback attempt.

| Tier | Agents | Timeout per attempt | Worst case per agent |
|---|---|---|---|
| fast | intake, enrichment | 30 s | 4 × 30 s + 1.5 s = **121.5 s** |
| strong | risk scoring, recommendation | 60 s | 4 × 60 s + 1.5 s = **241.5 s** |

A case can take at most **12 min 6 s** (2 × 121.5 + 2 × 241.5) before the gatekeeper
escalates it to a human. The normal case is a few seconds per call: intake took 1.4–2.1 s.

## 5. Real-time or batch: what changes

| | Real-time (Messages API) | Batch (Message Batches API) |
|---|---|---|
| Price | list price | **50% off** every input and output token |
| Time to a result | seconds per call | "most batches finishing in less than 1 hour"; results may take up to **24 hours**, and a batch that is not done by then expires |
| A case's 4 dependent calls | 4 calls back to back | **4 batches back to back**: stage *n* + 1 cannot be submitted until stage *n*'s results are in. Typically under ~4 hours; at worst ~4 days |
| Retry and fallback | `ResilientLLM`, within the 12-minute budget | a failed or expired request comes back in the results and has to go into the next batch |
| Prompt caching | normal | "best-effort", with hit rates of 30–98% |
| Data retention | standard | stored up to **29 days**; not eligible for zero data retention |

Sources: [Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing),
[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

The retention row matters for an insurer. No form identifiers reach the model, but the
applicant's free-text statement does. Under batch, that statement is stored with Anthropic
for up to 29 days.

## 6. Prompt caching, per agent

Caching starts at **512 tokens** of shared prefix on both models. A cache read is billed at
0.05× the input price, and a 5-minute write at 1.25×.

- **Intake: no.** Its system prompt is 977 characters, roughly 250–400 tokens, which is below
  the minimum, so the API would not cache it. Even if it were cached, the saving would be
  about $0.001 per call.
- **Risk scoring and recommendation: likely.** The rulebook is the same for every case and
  goes in the system prompt, so it is the prefix to cache. Whether to cache depends on its
  size (stage 7) and on whether cases arrive within 5 minutes of each other. In real time
  they do, so a write followed by one read already saves money. In a batch, hits are
  best-effort.

## 7. Conclusion

**Draft, to be confirmed with the stage 9 numbers.**

> Run **new applications in real time**: the applicant is waiting for a quote, and batch would
> turn a few seconds into hours, or in the worst case days, across four dependent stages.
> Run **renewals and re-underwriting of the existing book through the Batch API**: nobody is
> waiting, so the 50% discount is pure saving.

Stage 9 replaces this with measured numbers: cost per case, cost per 1,000 cases for each mode,
and the saving at an assumed monthly volume. Stage 10 adds the per-agent caching decision.
