"""enrichment_agent: code counts the records, the model proposes conflicts, code checks them."""

import pytest

from tests.builders import (
    a_claim,
    a_conflict,
    a_vehicle_record,
    a_violation,
    an_enrichment_reply,
    an_enrichment_view,
    an_mvr_record,
)
from underwriting.agents.enrichment import enrichment_agent
from underwriting.llm import InvalidLLMOutput
from underwriting.llm.fake import RecordingLLM, stub_llm

# The view's as_of is 2026-12-01, so the 5-year window starts on 2021-12-01.

AT_FAULT_CLAIM_COUNTS = [
    {"id": "at-fault-inside-window", "claim": a_claim(at_fault=True), "expected": 1},
    {"id": "not-at-fault", "claim": a_claim(at_fault=False), "expected": 0},
    {"id": "older-than-5-years", "claim": a_claim(at_fault=True, date="2021-11-30"), "expected": 0},
    {"id": "on-window-start", "claim": a_claim(at_fault=True, date="2021-12-01"), "expected": 1},
]

VIOLATION_COUNTS = [
    {"id": "inside-window", "violation": a_violation(date="2024-08-02"), "expected": 1},
    {"id": "older-than-5-years", "violation": a_violation(date="2020-05-01"), "expected": 0},
]

MAJOR_VIOLATIONS = [
    {"id": "dui-is-major", "type": "dui", "expected": 1},
    {"id": "reckless-is-major", "type": "reckless", "expected": 1},
    {"id": "speeding-is-minor", "type": "speeding", "expected": 0},
]

# Records that disagree with the clean disclosures in the default view.
ONE_AT_FAULT_CLAIM = {"claims": [a_claim(at_fault=True)]}
OLDER_VEHICLE = {"vehicle_record": a_vehicle_record(year=2018)}

# Conflicts the model gets wrong. Each must be rejected so the gatekeeper can rerun with feedback.
WRONG_CONFLICTS = [
    {
        "id": "wrong-record-count",
        "view": ONE_AT_FAULT_CLAIM,
        "conflict": a_conflict(on_record=3),
    },
    {
        "id": "wrong-disclosed-count",
        "view": ONE_AT_FAULT_CLAIM,
        "conflict": a_conflict(disclosed=2),
    },
    {
        "id": "counts-agree",
        "view": {},
        "conflict": a_conflict(on_record=0),
    },
    {
        "id": "no-claims-record",
        "view": {"claims": None},
        "conflict": a_conflict(),
    },
]


def _run(view=None, conflicts=(), **llm_options):
    llm = stub_llm(an_enrichment_reply(conflicts), **llm_options)
    return enrichment_agent(an_enrichment_view(**(view or {})), llm=llm)


def _conflict_fields(proposal):
    return [conflict.field for conflict in proposal.conflicts]


# ---------- code counts the records ----------


@pytest.mark.parametrize("case", AT_FAULT_CLAIM_COUNTS, ids=lambda c: c["id"])
def test_enrichment_agent_counts_at_fault_claims_in_5_years(case):
    proposal = _run(view={"claims": [case["claim"]], "disclosed_accidents_5y": None})

    assert proposal.at_fault_claims_5y == case["expected"]


@pytest.mark.parametrize("case", VIOLATION_COUNTS, ids=lambda c: c["id"])
def test_enrichment_agent_counts_violations_in_5_years(case):
    mvr = an_mvr_record(violations=[case["violation"]])

    proposal = _run(view={"mvr": mvr, "disclosed_violations_5y": None})

    assert proposal.violations_5y == case["expected"]


@pytest.mark.parametrize("case", MAJOR_VIOLATIONS, ids=lambda c: c["id"])
def test_enrichment_agent_classifies_major_violations(case):
    mvr = an_mvr_record(violations=[a_violation(type=case["type"])])

    proposal = _run(view={"mvr": mvr, "disclosed_violations_5y": None})

    assert proposal.major_violations_5y == case["expected"]


def test_enrichment_agent_no_mvr_record_leaves_violation_count_unknown():
    # Unknown is not zero: no record must never look like a clean record.
    assert _run(view={"mvr": None}).violations_5y is None


def test_enrichment_agent_no_claims_record_leaves_claim_count_unknown():
    assert _run(view={"claims": None}).at_fault_claims_5y is None


def test_enrichment_agent_takes_body_type_from_the_vehicle_record():
    # The applicant never states a body type; only the VIN record knows it.
    view = {"vehicle_record": a_vehicle_record(body_type="sports")}

    assert _run(view=view).vehicle_body_type == "sports"


def test_enrichment_agent_takes_licence_status_from_the_mvr():
    view = {"mvr": an_mvr_record(license_status="revoked")}

    assert _run(view=view).license_status == "revoked"


def test_enrichment_agent_no_mvr_leaves_licence_status_unknown():
    assert _run(view={"mvr": None}).license_status is None


def test_enrichment_agent_no_vehicle_record_leaves_body_type_unknown():
    assert _run(view={"vehicle_record": None}).vehicle_body_type is None


# ---------- conflicts: model proposes, code checks ----------


def test_enrichment_agent_keeps_a_correct_conflict():
    proposal = _run(view=ONE_AT_FAULT_CLAIM, conflicts=[a_conflict()])

    assert _conflict_fields(proposal) == ["disclosed_accidents_5y"]


def test_enrichment_agent_keeps_the_model_explanation():
    conflict = a_conflict(explanation="One at-fault claim in April 2025.")

    proposal = _run(view=ONE_AT_FAULT_CLAIM, conflicts=[conflict])

    assert proposal.conflicts[0].explanation == "One at-fault claim in April 2025."


def test_enrichment_agent_adds_an_accident_conflict_the_model_missed():
    # A missed conflict would let a misrepresentation through to approve.
    proposal = _run(view=ONE_AT_FAULT_CLAIM, conflicts=[])

    assert _conflict_fields(proposal) == ["disclosed_accidents_5y"]


def test_enrichment_agent_adds_a_vehicle_year_conflict_the_model_missed():
    proposal = _run(view=OLDER_VEHICLE, conflicts=[])

    assert _conflict_fields(proposal) == ["vehicle_year"]


def test_enrichment_agent_missing_disclosure_is_not_a_conflict():
    # Nothing was disclosed, so nothing can be contradicted; intake already marks it missing.
    proposal = _run(view={**ONE_AT_FAULT_CLAIM, "disclosed_accidents_5y": None})

    assert proposal.conflicts == []


@pytest.mark.parametrize("case", WRONG_CONFLICTS, ids=lambda c: c["id"])
def test_enrichment_agent_wrong_conflict_raises_invalid_llm_output(case):
    with pytest.raises(InvalidLLMOutput):
        _run(view=case["view"], conflicts=[case["conflict"]])


def test_enrichment_agent_wrong_conflict_error_names_the_field():
    with pytest.raises(InvalidLLMOutput, match="disclosed_accidents_5y"):
        _run(view=ONE_AT_FAULT_CLAIM, conflicts=[a_conflict(on_record=3)])


# ---------- model output and prompt ----------


def test_enrichment_agent_reply_not_json_raises_invalid_llm_output():
    with pytest.raises(InvalidLLMOutput):
        enrichment_agent(an_enrichment_view(), llm=stub_llm("No conflicts found."))


def test_enrichment_agent_records_token_usage_from_llm():
    assert _run(input_tokens=654).input_tokens == 654


def test_enrichment_agent_prompt_includes_feedback_reason():
    llm = RecordingLLM(an_enrichment_reply())

    enrichment_agent(an_enrichment_view(), llm=llm, feedback=["vehicle_year: missed conflict"])

    assert "vehicle_year: missed conflict" in llm.prompts[0]
