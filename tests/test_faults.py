"""Simulated timeouts: a model that never answers in time, injected beneath the tracer.

python -m underwriting CASE-C --simulate-timeout CASE-C            # fallback recovers
python -m underwriting CASE-C --simulate-timeout CASE-C --fallback-down   # case escalates

Only risk scoring on the named case times out. The fault sits where the real model would,
so the retries, the backoff, the fallback, the tracer and the gatekeeper all run for real.
"""

from datetime import UTC, datetime, timedelta

import pytest

from underwriting.cli import fault_for, parse_args
from underwriting.faults import TimingOut, inject_timeouts
from underwriting.llm import AllAttemptsFailed, LLMTimeout
from underwriting.llm.fake import FlakyLLM
from underwriting.llm.resilient import ResilientLLM
from underwriting.tracing import Tracer

RISK_REPLY = '{"factors": []}'


def _model(name):
    """A model that answers at once."""
    return FlakyLLM(fail_times=0, error=LLMTimeout, then=RISK_REPLY, model=name)


def _tracer():
    readings = iter(range(10_000))
    clock = lambda: datetime(2026, 12, 1, tzinfo=UTC) + timedelta(milliseconds=next(readings))  # noqa: E731
    return Tracer("CASE-C", clock=clock, prices={}, identifiers=[])


def _risk_llm(mode, tracer):
    """Risk scoring's client as the CLI builds it: fault beneath the tracer, beneath retries."""
    inject = inject_timeouts(mode)

    def wrap(client, *, fallback):
        return tracer.wrap(inject(client, fallback=fallback), fallback=fallback)

    return ResilientLLM(
        primary=wrap(_model("primary-model"), fallback=False),
        fallback=wrap(_model("fallback-model"), fallback=True),
        attempts=3,
        base_delay=0.5,
        sleep=lambda seconds: None,
    )


def _call(mode):
    """One risk scoring call under the fault. Returns the tracer."""
    tracer = _tracer()
    llm = _risk_llm(mode, tracer)
    with tracer.agent("risk_scoring"):
        try:
            llm("system", "prompt")
        except AllAttemptsFailed:
            pass  # the gatekeeper's job; here only the spans matter
    return tracer


# ---------- TimingOut ----------


def test_timing_out_raises_llm_timeout():
    with pytest.raises(LLMTimeout, match="simulated"):
        TimingOut(_model("primary-model"))("system", "prompt")


def test_timing_out_keeps_the_model_name():
    # The trace must show which model "timed out".
    assert TimingOut(_model("primary-model")).model == "primary-model"


def test_timing_out_never_calls_the_model():
    model = _model("primary-model")

    with pytest.raises(LLMTimeout):
        TimingOut(model)("system", "prompt")

    assert model.calls == 0


# ---------- inject_timeouts ----------


@pytest.mark.parametrize(
    ("mode", "fallback", "times_out"),
    [
        ("primary", False, True),
        ("primary", True, False),
        ("all", False, True),
        ("all", True, True),
        (None, False, False),
    ],
    ids=["primary-mode-primary", "primary-mode-fallback", "all-primary", "all-fallback", "off"],
)
def test_inject_timeouts(mode, fallback, times_out):
    client = inject_timeouts(mode)(_model("m"), fallback=fallback)

    assert isinstance(client, TimingOut) is times_out


# ---------- the whole retry path, traced ----------


def test_primary_timeouts_then_fallback_answers():
    spans = _call("primary").spans

    assert [(span.fallback_used, span.status) for span in spans] == [
        (False, "error"),
        (False, "error"),
        (False, "error"),
        (True, "ok"),
    ]


def test_primary_timeouts_are_traced_as_llm_timeout():
    assert {span.error_type for span in _call("primary").spans[:3]} == {"LLMTimeout"}


def test_primary_mode_roll_up_is_ok():
    # The fallback recovered: the agent succeeded, after 4 attempts.
    roll_up = _call("primary").agent_spans[0]

    assert (roll_up.status, roll_up.attempts) == ("ok", 4)


def test_all_mode_every_attempt_times_out():
    assert [span.status for span in _call("all").spans] == ["error"] * 4


def test_all_mode_roll_up_is_an_error():
    assert _call("all").agent_spans[0].status == "error"


# ---------- the CLI options ----------


def test_parse_args_cases_default_to_all_three():
    assert parse_args([]).cases == ["CASE-A", "CASE-B", "CASE-C"]


def test_parse_args_reads_the_simulated_case():
    assert parse_args(["CASE-C", "--simulate-timeout", "CASE-C"]).simulate_timeout == "CASE-C"


@pytest.mark.parametrize(
    ("argv", "case_id", "agent", "mode"),
    [
        (["--simulate-timeout", "CASE-C"], "CASE-C", "risk_scoring", "primary"),
        (["--simulate-timeout", "CASE-C", "--fallback-down"], "CASE-C", "risk_scoring", "all"),
        (["--simulate-timeout", "CASE-C"], "CASE-A", "risk_scoring", None),
        (["--simulate-timeout", "CASE-C"], "CASE-C", "intake", None),
        ([], "CASE-C", "risk_scoring", None),
    ],
    ids=["named-case", "fallback-down", "other-case", "other-agent", "no-simulation"],
)
def test_fault_for(argv, case_id, agent, mode):
    assert fault_for(case_id, agent, parse_args(argv)) == mode
