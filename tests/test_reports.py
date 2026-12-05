"""Reports read traces/<case>.jsonl: a per-agent table for one case, and cost across cases.

Every number comes from the spans the tracer wrote. Nothing is estimated here.
"""

import json

import pytest

from underwriting.reports import case_summary, cost_totals, read_trace, trace_table


def _attempt(agent, model, status="ok", fallback=False, tokens=(500, 100), cost=0.002):
    return {
        "kind": "attempt",
        "case_id": "CASE-T",
        "agent": agent,
        "attempt": 1,
        "model": model,
        "fallback_used": fallback,
        "duration_ms": 1500.0,
        "input_tokens": tokens[0],
        "output_tokens": tokens[1],
        "cost_usd": cost,
        "status": status,
        "error_type": None if status == "ok" else "LLMTimeout",
    }


def _agent(agent, cost=0.002, ms=1600.0, attempts=1, status="ok", tokens=(500, 100), **extra):
    return {
        **extra,
        "kind": "agent",
        "case_id": "CASE-T",
        "agent": agent,
        "duration_ms": ms,
        "attempts": attempts,
        "input_tokens": tokens[0],
        "output_tokens": tokens[1],
        "cost_usd": cost,
        "status": status,
        "error_type": None if status == "ok" else "LLMTimeout",
    }


SPANS = [
    _attempt("intake", "claude-sonnet-5-5"),
    _agent("intake", cost=0.002, ms=1600.0),
    _attempt("risk_scoring", "claude-opus-5-5", cost=0.010, tokens=(900, 300)),
    _agent("risk_scoring", cost=0.010, ms=4400.0, tokens=(900, 300)),
]


# ---------- read_trace ----------


def test_read_trace_reads_every_span(tmp_path):
    path = tmp_path / "CASE-T.jsonl"
    path.write_text("".join(json.dumps(span) + "\n" for span in SPANS))

    assert [span["kind"] for span in read_trace(path)] == ["attempt", "agent", "attempt", "agent"]


# ---------- case_summary ----------


def test_case_summary_sums_the_agent_costs():
    assert case_summary(SPANS)["cost_usd"] == pytest.approx(0.012)


def test_case_summary_sums_the_agent_durations():
    assert case_summary(SPANS)["duration_ms"] == 6000.0


def test_case_summary_counts_model_calls():
    # Attempts, not agents: a retried call costs time even when it costs no tokens.
    timed_out = _attempt("risk_scoring", "claude-opus-5-5", status="error", cost=0.0)

    assert case_summary([timed_out, *SPANS])["calls"] == 3


def test_case_summary_sums_tokens():
    assert case_summary(SPANS)["output_tokens"] == 400


def test_case_summary_unpriced_cost_is_none():
    # Unknown is not free.
    spans = [*SPANS, _agent("enrichment", cost=None)]

    assert case_summary(spans)["cost_usd"] is None


# ---------- cost_totals ----------


def test_cost_totals_real_time_is_the_sum_of_cases():
    summaries = [{"cost_usd": 0.01}, {"cost_usd": 0.03}]

    assert cost_totals(summaries, batch_discount=0.5)["real_time_usd"] == pytest.approx(0.04)


def test_cost_totals_batch_applies_the_discount():
    summaries = [{"cost_usd": 0.01}, {"cost_usd": 0.03}]

    assert cost_totals(summaries, batch_discount=0.5)["batch_usd"] == pytest.approx(0.02)


def test_cost_totals_per_1000_cases_uses_the_average():
    totals = cost_totals([{"cost_usd": 0.01}, {"cost_usd": 0.03}], batch_discount=0.5)

    assert totals["real_time_per_1000_usd"] == pytest.approx(20.0)


# ---------- trace_table ----------


def test_trace_table_has_one_row_per_agent():
    rows = trace_table(SPANS)

    assert [row["agent"] for row in rows] == ["intake", "risk_scoring"]


def test_trace_table_row_names_the_model_that_answered():
    assert trace_table(SPANS)[1]["models"] == "claude-opus-5-5"


def test_trace_table_shows_retries_then_fallback():
    spans = [
        _attempt("risk_scoring", "claude-opus-5-5", status="error", cost=0.0),
        _attempt("risk_scoring", "claude-opus-5-5", status="error", cost=0.0),
        _attempt("risk_scoring", "claude-opus-5-5", status="error", cost=0.0),
        _attempt("risk_scoring", "claude-sonnet-5-5", fallback=True),
        _agent("risk_scoring", attempts=4),
    ]

    assert trace_table(spans)[0]["models"] == "claude-opus-5-5 ×3 timeout → claude-sonnet-5-5"


def test_trace_table_agent_with_no_call_says_so():
    # Code decided alone (no factor applied, or a knock-out): no model, no cost.
    spans = [_agent("risk_scoring", cost=0.0, ms=0.2, attempts=0, tokens=(0, 0))]

    assert trace_table(spans)[0]["models"] == "no model call"


def test_trace_table_skipped_step_gives_the_reason():
    spans = [
        _agent(
            "risk_scoring",
            cost=0.0,
            ms=0.0,
            attempts=0,
            status="skipped",
            tokens=(0, 0),
            reason="knock-out KO-2",
        )
    ]

    assert trace_table(spans)[0]["models"] == "skipped: knock-out KO-2"


def test_trace_table_row_carries_what_the_step_received_and_produced():
    spans = [_agent("recommendation", input='{"facts": {}}', output='{"decision": "deny"}')]
    row = trace_table(spans)[0]

    assert (row["input"], row["output"]) == ('{"facts": {}}', '{"decision": "deny"}')


def test_trace_table_row_of_an_older_trace_has_no_input_or_output():
    # Traces written before steps recorded them still read.
    row = trace_table([_agent("intake")])[0]

    assert (row["input"], row["output"]) == (None, None)
