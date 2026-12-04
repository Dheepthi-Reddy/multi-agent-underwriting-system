"""Gatekeeper: the only writer to the ledger. Accept, reject and rerun once, or escalate."""

from datetime import UTC, datetime

import pytest

from tests.builders import (
    a_recommendation_proposal,
    a_risk_proposal,
    an_enrichment_proposal,
    an_intake_proposal,
)
from underwriting.gatekeeper import check_intake, submit
from underwriting.ledger import Ledger
from underwriting.llm import AllAttemptsFailed, Attempt, InvalidLLMOutput, LLMRequestRejected
from underwriting.record import CaseRecord
from underwriting.schemas import (
    EnrichmentProposal,
    IntakeProposal,
    RecommendationProposal,
    RiskProposal,
)

FOUR_FAILED_ATTEMPTS = [Attempt("primary-model", "LLMTimeout")] * 3 + [
    Attempt("fallback-model", "LLMTimeout")
]


class ScriptedAgent:
    """Stands in for an agent call: returns or raises one outcome per run, and keeps feedback."""

    def __init__(self, *outcomes):
        self._outcomes = list(outcomes)
        self.feedback = []

    def __call__(self, *, feedback):
        self.feedback.append(list(feedback))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _ledger():
    return Ledger("CASE-T", clock=lambda: datetime(2026, 12, 1, tzinfo=UTC))


def _intake(**overrides):
    return IntakeProposal.model_validate(an_intake_proposal(**overrides))


def _kinds(ledger):
    return [entry.kind for entry in ledger.entries]


def _bad_reply():
    return InvalidLLMOutput("annual_mileage: Field required")


# One row per path through a step. Each outcome is what one run of the agent gives.
STEP_OUTCOMES = [
    {"id": "valid-first-time", "outcomes": [_intake()], "kinds": ["accepted"]},
    {
        "id": "bad-reply-then-valid",
        "outcomes": [_bad_reply(), _intake()],
        "kinds": ["rejected", "accepted"],
    },
    {
        "id": "bad-reply-twice",
        "outcomes": [_bad_reply(), _bad_reply()],
        "kinds": ["rejected", "rejected", "escalated"],
    },
    {
        "id": "failed-check-then-valid",
        "outcomes": [_intake(licensed_since="1980-01-01"), _intake()],
        "kinds": ["rejected", "accepted"],
    },
    {
        "id": "all-attempts-failed",
        "outcomes": [AllAttemptsFailed(FOUR_FAILED_ATTEMPTS)],
        "kinds": ["escalated"],
    },
    {
        "id": "request-rejected",
        "outcomes": [LLMRequestRejected("401 invalid x-api-key")],
        "kinds": ["escalated"],
    },
]

# Intake cross-field check. The default applicant was born on 1986-05-14.
LICENCE_DATES = [
    {"id": "licensed-before-birth", "licensed_since": "1980-01-01", "rejected": True},
    {"id": "licensed-at-age-10", "licensed_since": "1996-05-14", "rejected": True},
    {"id": "licensed-at-age-16", "licensed_since": "2002-05-14", "rejected": False},
    {"id": "licence-date-missing", "licensed_since": None, "rejected": False},
]


# ---------- the paths through a step ----------


@pytest.mark.parametrize("case", STEP_OUTCOMES, ids=lambda c: c["id"])
def test_gatekeeper_step_outcome_appends_expected_entries(case):
    ledger = _ledger()

    submit(ledger, "intake", ScriptedAgent(*case["outcomes"]))

    assert _kinds(ledger) == case["kinds"]


def test_gatekeeper_accepted_entry_holds_the_proposal():
    ledger = _ledger()

    submit(ledger, "intake", ScriptedAgent(_intake(annual_mileage=18500)))

    assert ledger.entries[0].data["annual_mileage"] == 18500


def test_gatekeeper_returns_the_accepted_proposal():
    proposal = _intake(annual_mileage=18500)

    assert submit(_ledger(), "intake", ScriptedAgent(proposal)) == proposal


def test_gatekeeper_escalated_step_returns_none():
    agent = ScriptedAgent(AllAttemptsFailed(FOUR_FAILED_ATTEMPTS))

    assert submit(_ledger(), "intake", agent) is None


# ---------- reject, then rerun once with feedback ----------


def test_gatekeeper_first_run_has_no_feedback():
    agent = ScriptedAgent(_intake())

    submit(_ledger(), "intake", agent)

    assert agent.feedback == [[]]


def test_gatekeeper_rerun_receives_the_rejection_reasons():
    agent = ScriptedAgent(_bad_reply(), _intake())

    submit(_ledger(), "intake", agent)

    assert agent.feedback[1] == ["annual_mileage: Field required"]


def test_gatekeeper_rejected_entry_keeps_the_reasons():
    ledger = _ledger()

    submit(ledger, "intake", ScriptedAgent(_bad_reply(), _intake()))

    assert ledger.entries[0].data["reasons"] == ["annual_mileage: Field required"]


def test_gatekeeper_second_rejection_escalates_the_case():
    ledger = _ledger()

    submit(ledger, "intake", ScriptedAgent(_bad_reply(), _bad_reply()))

    assert CaseRecord.from_entries(ledger.entries).status == "ESCALATED_TO_HUMAN"


# ---------- model failures escalate without a rerun ----------


def test_gatekeeper_model_failure_is_not_rerun():
    # Retrying is ResilientLLM's job; by the time AllAttemptsFailed arrives, retries are spent.
    agent = ScriptedAgent(AllAttemptsFailed(FOUR_FAILED_ATTEMPTS), _intake())

    submit(_ledger(), "risk_scoring", agent)

    assert len(agent.feedback) == 1


def test_gatekeeper_escalation_reason_names_the_step_and_attempts():
    ledger = _ledger()

    submit(ledger, "risk_scoring", ScriptedAgent(AllAttemptsFailed(FOUR_FAILED_ATTEMPTS)))

    assert CaseRecord.from_entries(ledger.entries).escalation_reason == (
        "risk_scoring failed after 4 attempts (3 on primary-model, 1 on fallback-model)"
    )


def test_gatekeeper_escalated_case_runs_no_further_step():
    ledger = _ledger()
    submit(ledger, "intake", ScriptedAgent(AllAttemptsFailed(FOUR_FAILED_ATTEMPTS)))
    enrichment = ScriptedAgent(EnrichmentProposal.model_validate(an_enrichment_proposal()))

    submit(ledger, "enrichment", enrichment)

    assert enrichment.feedback == []


def test_gatekeeper_unexpected_error_is_not_swallowed():
    # A bug must crash loudly, never become an outcome.
    with pytest.raises(ZeroDivisionError):
        submit(_ledger(), "intake", ScriptedAgent(ZeroDivisionError("bug")))


# ---------- each step owns one section ----------


def test_gatekeeper_accepts_a_risk_proposal_for_risk_scoring():
    ledger = _ledger()

    submit(ledger, "risk_scoring", ScriptedAgent(RiskProposal.model_validate(a_risk_proposal())))

    assert _kinds(ledger) == ["accepted"]


def test_gatekeeper_enrichment_proposal_for_risk_scoring_raises_type_error():
    enrichment_proposal = EnrichmentProposal.model_validate(an_enrichment_proposal())

    with pytest.raises(TypeError):
        submit(_ledger(), "risk_scoring", ScriptedAgent(enrichment_proposal))


def test_gatekeeper_risk_proposal_for_enrichment_raises_type_error():
    risk_proposal = RiskProposal.model_validate(a_risk_proposal())

    with pytest.raises(TypeError):
        submit(_ledger(), "enrichment", ScriptedAgent(risk_proposal))


def test_gatekeeper_accepts_a_recommendation_proposal():
    ledger = _ledger()
    proposal = RecommendationProposal.model_validate(a_recommendation_proposal())

    submit(ledger, "recommendation", ScriptedAgent(proposal))

    assert _kinds(ledger) == ["accepted"]


def test_gatekeeper_risk_proposal_for_recommendation_raises_type_error():
    risk_proposal = RiskProposal.model_validate(a_risk_proposal())

    with pytest.raises(TypeError):
        submit(_ledger(), "recommendation", ScriptedAgent(risk_proposal))


def test_gatekeeper_proposal_for_another_step_raises_type_error():
    enrichment_proposal = EnrichmentProposal.model_validate(an_enrichment_proposal())

    with pytest.raises(TypeError):
        submit(_ledger(), "intake", ScriptedAgent(enrichment_proposal))


# ---------- intake cross-field check ----------


@pytest.mark.parametrize("case", LICENCE_DATES, ids=lambda c: c["id"])
def test_check_intake_licence_date_against_birth_date(case):
    reasons = check_intake(_intake(licensed_since=case["licensed_since"]))

    assert bool(reasons) is case["rejected"]


def test_check_intake_reason_names_the_field():
    reasons = check_intake(_intake(licensed_since="1980-01-01"))

    assert reasons[0].startswith("licensed_since:")
