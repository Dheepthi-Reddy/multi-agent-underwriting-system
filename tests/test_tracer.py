"""Tracer: one span per LLM attempt and one roll-up per agent, written to traces/<case_id>.jsonl.

The clock is a fake that moves 250 ms per reading, so every duration below is exact.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel

from underwriting.llm import AllAttemptsFailed, LLMTimeout
from underwriting.llm.fake import FlakyLLM, stub_llm
from underwriting.llm.resilient import ResilientLLM
from underwriting.tracing import Tracer

START = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
PRICES = {"fake-primary": (2.0, 10.0), "fake-fallback": (4.0, 20.0)}  # $ per million tokens
# The applicant's identifiers, as identifiers(application) would list them.
IDENTIFIERS = ["Sam Lee", "D1234567", "4T1B11HK5MU000001"]
# A prompt and a reply that happen to contain identifiers, as a safety-net test would need.
PROMPT = "<statement>\nI am Sam Lee, licence D1234567. Vehicle: 2021 Toyota Camry.\n</statement>"
REPLY = '{"annual_mileage": 12000, "vin": "4T1B11HK5MU000001"}'


def _clock(step_ms=250):
    """Returns START, START + 250 ms, START + 500 ms, ... one step per reading."""
    readings = iter(range(10_000))
    return lambda: START + timedelta(milliseconds=step_ms * next(readings))


def _tracer(**options):
    return Tracer("CASE-T", clock=_clock(), prices=PRICES, identifiers=IDENTIFIERS, **options)


def _primary(**options):
    return stub_llm(REPLY, model="fake-primary", **options)


def _one_call(llm=None, *, fallback=False, prompt=None, tracer=None):
    """One traced call inside an 'intake' agent block. Returns the tracer."""
    tracer = tracer or _tracer()
    traced = tracer.wrap(llm or _primary(), fallback=fallback)
    with tracer.agent("intake"):
        traced("system", prompt or PROMPT)
    return tracer


def _failed_call(tracer=None):
    """One traced call that times out, inside an 'intake' block; the timeout is caught here."""
    tracer = tracer or _tracer()
    timing_out = FlakyLLM(fail_times=1, error=LLMTimeout, then="{}", model="fake-primary")
    traced = tracer.wrap(timing_out)
    with tracer.agent("intake"):
        with pytest.raises(LLMTimeout):
            traced("system", "prompt")
    return tracer


def _resilient_all_failed(tracer):
    """Primary and fallback both time out: 4 traced attempts, then AllAttemptsFailed."""
    primary = FlakyLLM(fail_times=99, error=LLMTimeout, then="{}", model="fake-primary")
    fallback = FlakyLLM(fail_times=99, error=LLMTimeout, then="{}", model="fake-fallback")
    llm = ResilientLLM(
        primary=tracer.wrap(primary),
        fallback=tracer.wrap(fallback, fallback=True),
        attempts=3,
        base_delay=0.5,
        sleep=lambda seconds: None,
    )
    with tracer.agent("risk_scoring"):
        with pytest.raises(AllAttemptsFailed):
            llm("system", "prompt")
    return tracer


# ---------- attempt spans: what was called ----------


def test_tracer_records_one_span_per_call():
    tracer = _tracer()
    traced = tracer.wrap(_primary())
    with tracer.agent("intake"):
        traced("system", "first")
        traced("system", "second")

    assert len(tracer.spans) == 2


def test_tracer_numbers_attempts_within_an_agent():
    tracer = _tracer()
    traced = tracer.wrap(_primary())
    with tracer.agent("intake"):
        traced("system", "first")
        traced("system", "rerun with feedback")

    assert [span.attempt for span in tracer.spans] == [1, 2]


def test_tracer_restarts_attempt_numbers_for_each_agent():
    tracer = _tracer()
    traced = tracer.wrap(_primary())
    with tracer.agent("intake"):
        traced("system", "prompt")
    with tracer.agent("enrichment"):
        traced("system", "prompt")

    assert [span.attempt for span in tracer.spans] == [1, 1]


def test_tracer_span_records_the_case_id():
    assert _one_call().spans[0].case_id == "CASE-T"


def test_tracer_span_records_the_agent():
    assert _one_call().spans[0].agent == "intake"


def test_tracer_span_records_the_model_that_answered():
    assert _one_call().spans[0].model == "fake-primary"


def test_tracer_span_records_fallback_used():
    assert _one_call(fallback=True).spans[0].fallback_used is True


def test_tracer_span_records_started_at_from_the_clock():
    # Reading 0 opens the agent block; reading 1 starts the call.
    assert _one_call().spans[0].started_at == START + timedelta(milliseconds=250)


def test_tracer_span_duration_ms_comes_from_injected_clock():
    assert _one_call().spans[0].duration_ms == 250


def test_tracer_span_records_input_tokens():
    assert _one_call(_primary(input_tokens=1000)).spans[0].input_tokens == 1000


def test_tracer_span_records_output_tokens():
    assert _one_call(_primary(output_tokens=100)).spans[0].output_tokens == 100


def test_tracer_span_status_is_ok_when_the_model_answers():
    assert _one_call().spans[0].status == "ok"


def test_tracer_wrapped_client_exposes_the_model():
    # ResilientLLM names attempts by it, so wrapping must not hide it.
    flaky = FlakyLLM(fail_times=0, error=LLMTimeout, then="{}", model="fake-primary")

    assert _tracer().wrap(flaky).model == "fake-primary"


def test_tracer_call_outside_an_agent_block_raises_runtime_error():
    # Every span must say which agent it belongs to.
    traced = _tracer().wrap(_primary())

    with pytest.raises(RuntimeError, match="agent"):
        traced("system", "prompt")


# ---------- attempt spans: input and output, masked ----------


def test_tracer_span_input_is_the_prompt():
    assert "Vehicle: 2021 Toyota Camry" in _one_call().spans[0].input


def test_tracer_span_input_masks_license_number():
    assert "D1234567" not in _one_call().spans[0].input


def test_tracer_span_output_is_the_reply():
    assert '"annual_mileage": 12000' in _one_call().spans[0].output


def test_tracer_span_output_masks_vin():
    assert "4T1B11HK5MU000001" not in _one_call().spans[0].output


# ---------- attempt spans: cost ----------


def test_tracer_span_cost_uses_the_price_of_the_model_that_answered():
    # 1,000 in at $2/M plus 100 out at $10/M = $0.002 + $0.001.
    llm = _primary(input_tokens=1000, output_tokens=100)

    assert _one_call(llm).spans[0].cost_usd == pytest.approx(0.003)


def test_tracer_span_cost_of_unpriced_model_is_none():
    # Unknown is not free: a missing price must show as missing, never as $0.
    llm = stub_llm(REPLY, model="unpriced-model")

    assert _one_call(llm).spans[0].cost_usd is None


# ---------- attempt spans: failures ----------


def test_tracer_failed_attempt_status_is_error():
    assert _failed_call().spans[0].status == "error"


def test_tracer_failed_attempt_records_the_error_type():
    assert _failed_call().spans[0].error_type == "LLMTimeout"


def test_tracer_failed_attempt_records_the_model_that_was_called():
    assert _failed_call().spans[0].model == "fake-primary"


def test_tracer_failed_attempt_costs_nothing():
    assert _failed_call().spans[0].cost_usd == 0.0


def test_tracer_traces_every_resilient_attempt():
    tracer = _resilient_all_failed(_tracer())

    assert [span.attempt for span in tracer.spans] == [1, 2, 3, 4]


def test_tracer_marks_only_the_fallback_attempt():
    tracer = _resilient_all_failed(_tracer())

    assert [span.fallback_used for span in tracer.spans] == [False, False, False, True]


# ---------- agent roll-up spans ----------


def test_tracer_writes_one_roll_up_per_agent_in_order():
    tracer = _tracer()
    traced = tracer.wrap(_primary())
    for agent in ["intake", "enrichment"]:
        with tracer.agent(agent):
            traced("system", "prompt")

    assert [span.agent for span in tracer.agent_spans] == ["intake", "enrichment"]


def test_tracer_roll_up_counts_attempts():
    assert _resilient_all_failed(_tracer()).agent_spans[0].attempts == 4


def test_tracer_roll_up_sums_input_tokens():
    tracer = _tracer()
    traced = tracer.wrap(_primary(input_tokens=600))
    with tracer.agent("intake"):
        traced("system", "first")
        traced("system", "rerun")

    assert tracer.agent_spans[0].input_tokens == 1200


def test_tracer_roll_up_sums_cost():
    tracer = _tracer()
    traced = tracer.wrap(_primary(input_tokens=1000, output_tokens=100))
    with tracer.agent("intake"):
        traced("system", "first")
        traced("system", "rerun")

    assert tracer.agent_spans[0].cost_usd == pytest.approx(0.006)


def test_tracer_roll_up_cost_is_none_when_any_attempt_is_unpriced():
    tracer = _tracer()
    priced, unpriced = _primary(), stub_llm("{}", model="unpriced-model")
    with tracer.agent("intake"):
        tracer.wrap(priced)("system", "first")
        tracer.wrap(unpriced)("system", "second")

    assert tracer.agent_spans[0].cost_usd is None


def test_tracer_roll_up_duration_spans_the_whole_block():
    # Readings: block opens at 0, call starts at 250 and ends at 500, block closes at 750.
    assert _one_call().agent_spans[0].duration_ms == 750


def test_tracer_roll_up_status_is_ok_when_the_last_attempt_answered():
    assert _one_call().agent_spans[0].status == "ok"


def test_tracer_roll_up_status_is_error_when_the_last_attempt_failed():
    # The gatekeeper catches AllAttemptsFailed, so the block itself ends normally.
    assert _resilient_all_failed(_tracer()).agent_spans[0].status == "error"


def test_tracer_roll_up_status_is_error_when_an_exception_escapes():
    tracer = _tracer()
    with pytest.raises(ZeroDivisionError):
        with tracer.agent("intake"):
            raise ZeroDivisionError("bug")

    assert tracer.agent_spans[0].status == "error"


# ---------- traces/<case_id>.jsonl ----------


def test_tracer_file_has_one_json_line_per_span(tmp_path):
    path = tmp_path / "CASE-T.jsonl"

    _one_call(tracer=_tracer(path=path))

    kinds = [json.loads(line)["kind"] for line in path.read_text().splitlines()]
    assert kinds == ["attempt", "agent"]


def test_tracer_file_masks_license_number(tmp_path):
    path = tmp_path / "CASE-T.jsonl"

    _one_call(tracer=_tracer(path=path))

    assert "D1234567" not in path.read_text()


# ---------- each step: what the agent received and what it produced ----------
# A step decided by code alone (a knock-out deny, a score with no factor) makes no model call,
# so it has no attempt span: its roll-up is the only place its input and output can show.


class _Proposal(BaseModel):
    decision: str
    vin: str


def _step(received=None, produced=None, tracer=None):
    """One 'recommendation' block that records what is given. Returns its roll-up span."""
    tracer = tracer or _tracer()
    with tracer.agent("recommendation") as step:
        if received is not None:
            step.received(received)
        if produced is not None:
            step.produced(produced)
    return tracer.agent_spans[-1]


def test_tracer_roll_up_records_what_the_agent_received():
    assert _step(received="the case").input == "the case"


def test_tracer_roll_up_records_what_the_agent_produced():
    assert _step(produced="the decision").output == "the decision"


def test_tracer_roll_up_masks_what_the_agent_received():
    span = _step(received=PROMPT)

    assert ("Sam Lee" in span.input, "Sam****" in span.input) == (False, True)


def test_tracer_roll_up_masks_what_the_agent_produced():
    assert "4T1B11HK5MU000001" not in _step(produced=REPLY).output


def test_tracer_roll_up_writes_a_model_as_json():
    span = _step(produced=_Proposal(decision="deny", vin="4T1B11HK5MU000001"))

    assert json.loads(span.output) == {"decision": "deny", "vin": "4T1" + "*" * 14}


def test_tracer_roll_up_writes_a_dict_as_json():
    assert json.loads(_step(received={"driver_age": 27}).input) == {"driver_age": 27}


def test_tracer_roll_up_without_input_or_output_records_none():
    span = _step()

    assert (span.input, span.output) == (None, None)


def test_tracer_file_holds_what_the_agent_received(tmp_path):
    path = tmp_path / "CASE-T.jsonl"

    _step(received="the case", tracer=_tracer(path=path))

    assert json.loads(path.read_text().splitlines()[-1])["input"] == "the case"


# ---------- a step that did not run is still in the trace ----------


def _skipped(tracer=None):
    tracer = tracer or _tracer()
    tracer.skip("risk_scoring", reason="knock-out KO-2: the case is denied without a score")
    return tracer.agent_spans[-1]


def test_tracer_skip_records_the_step():
    assert _skipped().agent == "risk_scoring"


def test_tracer_skip_status_is_skipped():
    assert _skipped().status == "skipped"


def test_tracer_skip_records_the_reason():
    assert _skipped().reason == "knock-out KO-2: the case is denied without a score"


def test_tracer_skip_costs_nothing():
    span = _skipped()

    assert (span.attempts, span.input_tokens, span.output_tokens, span.cost_usd) == (0, 0, 0, 0.0)


def test_tracer_skip_takes_no_time():
    assert _skipped().duration_ms == 0.0


def test_tracer_skip_is_written_to_the_file(tmp_path):
    path = tmp_path / "CASE-T.jsonl"

    _skipped(tracer=_tracer(path=path))

    assert json.loads(path.read_text().splitlines()[-1])["status"] == "skipped"
