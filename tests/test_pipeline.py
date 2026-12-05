"""run_case: one case end to end. Intake, enrichment, risk scoring, recommendation, in order.

Every step goes through the gatekeeper and runs inside a tracer agent block. Each view is built
from the ledger when its step starts. A step that escalates stops the case: later agents never
run. These tests use the real mock applications, lookups and rulebook, with fake models whose
replies are the simplest valid ones, so the outcome comes from code, not from a model.
"""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from underwriting.applications import identifiers, load_application
from underwriting.cli import summary
from underwriting.ledger import Ledger
from underwriting.llm import AllAttemptsFailed, Attempt
from underwriting.llm.fake import RecordingLLM, exploding_llm, stub_llm
from underwriting.lookups import Lookups
from underwriting.pipeline import CaseResult, run_case
from underwriting.rulebook import load_rulebook
from underwriting.tracing import Tracer

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 12, 1)
LOOKUPS = Lookups.from_dir(ROOT / "data" / "lookups")
RULEBOOK = load_rulebook(ROOT / "config" / "rulebook.toml")

INTAKE_REPLY = '{"mentions": [], "injection_suspected": false}'
NO_CONFLICTS = '{"conflicts": []}'  # code adds any conflict the model misses
NO_FACTORS = '{"factors": []}'  # code adds every factor that applies, at its maximum weight
APPROVE = '{"decision": "approve", "rationale": "Low risk.", "cites": ["driver_age"]}'
TIMED_OUT = AllAttemptsFailed(
    [Attempt("primary-model", "LLMTimeout")] * 3 + [Attempt("fallback-model", "LLMTimeout")]
)

GOLDEN = [
    {"case": "CASE-A", "decision": "approve", "rules": [], "band": "low"},
    # B is knocked out (KO-2) after enrichment, so it is never scored.
    {"case": "CASE-B", "decision": "deny", "rules": ["KO-2"], "band": None},
    {"case": "CASE-C", "decision": "refer", "rules": ["RF-2"], "band": "medium"},
]


def _timing_out(system, prompt):
    raise TIMED_OUT


def _llms(**overrides):
    llms = {
        "intake": stub_llm(INTAKE_REPLY),
        "enrichment": stub_llm(NO_CONFLICTS),
        "risk_scoring": stub_llm(NO_FACTORS),
        "recommendation": stub_llm(APPROVE),
    }
    return {**llms, **overrides}


def _clock():
    readings = iter(range(10_000))
    return lambda: datetime(2026, 12, 1, tzinfo=UTC) + timedelta(milliseconds=next(readings))


def _tracer(case_id):
    return Tracer(case_id, clock=_clock(), prices={}, identifiers=[])


def _run(case_id, llms=None, tracer=None, ledger=None):
    return run_case(
        case_id,
        load_application(ROOT / "data" / "applications" / f"{case_id}.json"),
        llms=llms or _llms(),
        lookups=LOOKUPS,
        rulebook=RULEBOOK,
        as_of=AS_OF,
        tracer=tracer or _tracer(case_id),
        ledger=ledger or Ledger(case_id, clock=_clock()),
    )


# ---------- golden outcomes on the mock applications ----------


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: c["case"])
def test_run_case_decision(case):
    assert _run(case["case"]).decision == case["decision"]


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: c["case"])
def test_run_case_rules(case):
    assert _run(case["case"]).rules == case["rules"]


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: c["case"])
def test_run_case_band(case):
    assert _run(case["case"]).band == case["band"]


def test_run_case_completed_case_status():
    assert _run("CASE-A").status == "COMPLETED"


def test_run_case_accepts_one_proposal_per_step():
    ledger = Ledger("CASE-A", clock=_clock())

    _run("CASE-A", ledger=ledger)

    assert [(entry.step, entry.kind) for entry in ledger.entries] == [
        ("intake", "accepted"),
        ("enrichment", "accepted"),
        ("risk_scoring", "accepted"),
        ("recommendation", "accepted"),
    ]


# ---------- calls code makes unnecessary ----------


def test_run_case_a_makes_no_risk_call():
    # Nothing in case A triggers a factor, so there is nothing for a model to weigh.
    llms = _llms(risk_scoring=exploding_llm("risk model called for CASE-A"))

    assert _run("CASE-A", llms=llms).decision == "approve"


def test_run_case_b_makes_no_recommendation_call():
    # B's DUI is a knock-out (KO-2): code denies without asking a model.
    llms = _llms(recommendation=exploding_llm("recommendation model called for CASE-B"))

    assert _run("CASE-B", llms=llms).decision == "deny"


def test_run_case_b_makes_no_risk_call():
    # KO-2 needs only enrichment's facts: a score would change nothing, so none is paid for.
    llms = _llms(risk_scoring=exploding_llm("risk model called for a knocked-out case"))

    assert _run("CASE-B", llms=llms).decision == "deny"


def test_run_case_knocked_out_case_skips_risk_scoring_in_the_ledger():
    ledger = Ledger("CASE-B", clock=_clock())

    _run("CASE-B", ledger=ledger)

    assert [entry.step for entry in ledger.entries] == ["intake", "enrichment", "recommendation"]


def test_run_case_knocked_out_case_traces_risk_scoring_as_skipped():
    # The trace shows every step, so a reader sees why B has no score rather than a gap.
    tracer = _tracer("CASE-B")

    _run("CASE-B", tracer=tracer)

    assert [(span.agent, span.status) for span in tracer.agent_spans] == [
        ("intake", "ok"),
        ("enrichment", "ok"),
        ("risk_scoring", "skipped"),
        ("recommendation", "ok"),
    ]


def test_run_case_knocked_out_risk_scoring_skip_names_the_knock_out():
    tracer = _tracer("CASE-B")

    _run("CASE-B", tracer=tracer)

    assert "KO-2" in tracer.agent_spans[2].reason


def test_run_case_knocked_out_case_has_no_score():
    assert _run("CASE-B").score is None


def test_run_case_enrichment_never_sees_an_identifier():
    llm = RecordingLLM(NO_CONFLICTS)

    _run("CASE-A", llms=_llms(enrichment=llm))

    assert "B4820193" not in llm.prompts[0]


# ---------- escalation stops the case ----------


def test_run_case_risk_scoring_timeout_escalates():
    result = _run("CASE-C", llms=_llms(risk_scoring=_timing_out))

    assert (result.status, result.decision) == ("ESCALATED_TO_HUMAN", None)


def test_run_case_escalation_reason_names_the_step():
    result = _run("CASE-C", llms=_llms(risk_scoring=_timing_out))

    assert result.escalation_reason.startswith("risk_scoring")


def test_run_case_escalated_case_runs_no_later_agent():
    llms = _llms(
        intake=_timing_out,
        enrichment=exploding_llm("enrichment ran after intake escalated"),
        risk_scoring=exploding_llm("risk ran after intake escalated"),
        recommendation=exploding_llm("recommendation ran after intake escalated"),
    )

    assert _run("CASE-A", llms=llms).status == "ESCALATED_TO_HUMAN"


# ---------- tracing ----------


def test_run_case_traces_one_roll_up_per_agent_in_order():
    tracer = _tracer("CASE-C")

    _run("CASE-C", tracer=tracer)

    assert [span.agent for span in tracer.agent_spans] == [
        "intake",
        "enrichment",
        "risk_scoring",
        "recommendation",
    ]


def test_run_case_escalated_case_traces_later_steps_as_skipped():
    tracer = _tracer("CASE-C")

    _run("CASE-C", llms=_llms(risk_scoring=_timing_out), tracer=tracer)

    assert [(span.agent, span.status) for span in tracer.agent_spans] == [
        ("intake", "ok"),
        ("enrichment", "ok"),
        ("risk_scoring", "error"),
        ("recommendation", "skipped"),
    ]


def test_run_case_skip_after_escalation_names_the_step_that_escalated():
    tracer = _tracer("CASE-C")

    _run("CASE-C", llms=_llms(risk_scoring=_timing_out), tracer=tracer)

    assert "risk_scoring" in tracer.agent_spans[3].reason


def test_run_case_escalated_step_output_says_it_was_escalated():
    tracer = _tracer("CASE-C")

    _run("CASE-C", llms=_llms(risk_scoring=_timing_out), tracer=tracer)

    assert tracer.agent_spans[2].output.startswith("ESCALATED_TO_HUMAN")


# ---------- tracing: what each step received and produced ----------


def _spans(case_id):
    tracer = Tracer(
        case_id,
        clock=_clock(),
        prices={},
        identifiers=identifiers(
            load_application(ROOT / "data" / "applications" / f"{case_id}.json")
        ),
    )
    _run(case_id, tracer=tracer)
    return {span.agent: span for span in tracer.agent_spans}


def test_run_case_every_step_that_ran_records_input_and_output():
    spans = _spans("CASE-C")

    assert all(span.input and span.output for span in spans.values())


def test_run_case_intake_input_is_the_application_masked():
    # The intake step receives the whole form; the trace must not show who the applicant is.
    application = load_application(ROOT / "data" / "applications" / "CASE-A.json")

    assert application.applicant.name not in _spans("CASE-A")["intake"].input


def test_run_case_risk_scoring_input_is_its_view():
    assert "driver_age" in _spans("CASE-C")["risk_scoring"].input


def test_run_case_step_output_is_the_accepted_proposal():
    assert json.loads(_spans("CASE-C")["recommendation"].output)["decision"] == "refer"


def test_run_case_code_only_deny_is_in_the_trace():
    # B is denied by KO-2 with no model call: the trace still shows the decision.
    assert json.loads(_spans("CASE-B")["recommendation"].output)["decision"] == "deny"


def test_run_case_score_without_a_model_call_is_in_the_trace():
    # No factor applies to A, so code scores it 0 without a call.
    assert json.loads(_spans("CASE-A")["risk_scoring"].output)["score"] == 0


# ---------- no state shared between cases ----------


def test_run_case_one_case_does_not_change_the_next():
    # C after A must be C's outcome alone: a fresh ledger, record and views per case.
    _run("CASE-A")

    assert _run("CASE-C").decision == "refer"


# ---------- the CLI's one line per case ----------


@pytest.mark.parametrize(
    ("result", "line"),
    [
        (
            CaseResult("CASE-A", "COMPLETED", "approve", [], 0, "low", None),
            "CASE-A approve (score 0, low)",
        ),
        (
            CaseResult("CASE-B", "COMPLETED", "deny", ["RF-2"], 80, "high", None),
            "CASE-B deny (score 80, high) rules: RF-2",
        ),
        (
            CaseResult(
                "CASE-C", "ESCALATED_TO_HUMAN", None, [], None, None, "risk_scoring timed out"
            ),
            "CASE-C escalated: risk_scoring timed out",
        ),
        (
            CaseResult("CASE-B", "COMPLETED", "deny", ["KO-2"], None, None, None),
            "CASE-B deny (not scored) rules: KO-2",
        ),
    ],
    ids=["approve", "deny-with-rule", "escalated", "knocked-out"],
)
def test_summary_line(result, line):
    assert summary(result) == line
