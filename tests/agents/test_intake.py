"""intake_agent with a stubbed model: one call in, a proposal out, nothing written."""

import pytest

from tests.builders import a_vehicle, an_application, an_intake_reply
from underwriting.agents.intake import intake_agent
from underwriting.llm import InvalidLLMOutput
from underwriting.llm.fake import RecordingLLM, stub_llm

# Each test overrides a field with a value that differs from the builder's default,
# so a hard-coded or default value cannot pass by accident.

# Replies the agent must reject. Each one is a way a real model gets it wrong.
INVALID_REPLIES = [
    {"id": "not-json", "reply": "Sure! Here is the applicant: {age: 32"},
    {"id": "json-after-prose", "reply": "Here are the facts: " + an_intake_reply()},
    {"id": "missing-required-key", "reply": an_intake_reply(drop=("annual_mileage",))},
    {"id": "mileage-in-words", "reply": an_intake_reply(annual_mileage="about twelve thousand")},
    {"id": "negative-mileage", "reply": an_intake_reply(annual_mileage=-500)},
    {"id": "negative-accident-count", "reply": an_intake_reply(disclosed_accidents_5y=-1)},
    {"id": "unknown-primary-use", "reply": an_intake_reply(primary_use="racing")},
    {"id": "unexpected-gender-field", "reply": an_intake_reply(gender="female")},
    {"id": "unexpected-vehicle-field", "reply": an_intake_reply(vehicle=a_vehicle(colour="red"))},
]

# Code decides what is missing from the nulls, whatever list the model sends.
MISSING_FIELDS = [
    {
        "id": "null-licence-not-listed",
        "reply": an_intake_reply(license_number=None, missing_fields=[]),
        "expected": ["license_number"],
    },
    {
        "id": "null-vin-not-listed",
        "reply": an_intake_reply(vehicle=a_vehicle(vin=None), missing_fields=[]),
        "expected": ["vehicle.vin"],
    },
    {
        "id": "present-mileage-listed",
        "reply": an_intake_reply(annual_mileage=12000, missing_fields=["annual_mileage"]),
        "expected": [],
    },
]


# ---------- intake_agent: happy path ----------


def test_intake_agent_extracts_annual_mileage():
    llm = stub_llm(an_intake_reply(annual_mileage=18500))

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.annual_mileage == 18500


def test_intake_agent_extracts_disclosed_accident_count():
    llm = stub_llm(an_intake_reply(disclosed_accidents_5y=2))

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.disclosed_accidents_5y == 2


def test_intake_agent_extracts_vehicle_year():
    llm = stub_llm(an_intake_reply(vehicle=a_vehicle(year=2019)))

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.vehicle.year == 2019


def test_intake_agent_records_token_usage_from_llm():
    llm = stub_llm(an_intake_reply(), input_tokens=321)

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.input_tokens == 321


def test_intake_agent_reply_in_json_code_fence_is_parsed():
    # Models often wrap JSON in a ```json fence; the design accepts exactly that wrapper.
    llm = stub_llm("```json\n" + an_intake_reply(annual_mileage=18500) + "\n```")

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.annual_mileage == 18500


# ---------- intake_agent: invalid model output ----------


@pytest.mark.parametrize("case", INVALID_REPLIES, ids=lambda c: c["id"])
def test_intake_agent_invalid_reply_raises_invalid_llm_output(case):
    with pytest.raises(InvalidLLMOutput):
        intake_agent(an_application(), llm=stub_llm(case["reply"]))


def test_intake_agent_missing_key_error_names_the_field():
    # The gatekeeper sends this message back to the model as feedback, so it must say what is wrong.
    llm = stub_llm(an_intake_reply(drop=("annual_mileage",)))

    with pytest.raises(InvalidLLMOutput, match="annual_mileage"):
        intake_agent(an_application(), llm=llm)


# ---------- intake_agent: missing fields ----------


@pytest.mark.parametrize("case", MISSING_FIELDS, ids=lambda c: c["id"])
def test_intake_agent_missing_fields_follow_the_nulls(case):
    proposal = intake_agent(an_application(), llm=stub_llm(case["reply"]))

    assert proposal.missing_fields == case["expected"]


# ---------- intake_agent: prompt ----------


def test_intake_agent_prompt_wraps_application_in_tags():
    # The tags mark the application as data, so instructions inside it are easier to ignore.
    llm = RecordingLLM(an_intake_reply())

    intake_agent(an_application(), llm=llm)

    assert f"<application>\n{an_application()}\n</application>" in llm.prompts[0]


def test_intake_agent_prompt_includes_feedback_reason():
    # On a rerun the gatekeeper passes back what was wrong with the last reply.
    llm = RecordingLLM(an_intake_reply())

    intake_agent(an_application(), llm=llm, feedback=["annual_mileage: Field required"])

    assert "annual_mileage: Field required" in llm.prompts[0]
