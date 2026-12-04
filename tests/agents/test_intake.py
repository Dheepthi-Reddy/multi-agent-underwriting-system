"""intake_agent: code reads the form; the model reads only the statement; code checks its quotes."""

import pytest

from tests.builders import a_form_section, a_mention, a_statement_reply, an_application_form
from underwriting.agents.intake import intake_agent
from underwriting.applications import parse_application
from underwriting.llm import InvalidLLMOutput
from underwriting.llm.fake import RecordingLLM, stub_llm

# The builder's statement: "I drive to the office on weekdays and run errands at the weekend.
# No accidents." Every quote below is checked against it.

# Identifiers in the builder's form. None of them may reach the model.
IDENTIFIERS = ["Sam Lee", "1986-05-14", "D1234567", "4T1B11HK5MU000001", "12 Elm Street"]

# Replies the agent must reject. Each one is a way a real model gets it wrong.
INVALID_REPLIES = [
    {"id": "not-json", "reply": "The applicant mentions no accidents."},
    {"id": "json-after-prose", "reply": "Here you go: " + a_statement_reply()},
    {"id": "missing-injection-flag", "reply": '{"mentions": []}'},
    {"id": "unknown-topic", "reply": a_statement_reply([a_mention(topic="weather")])},
    {"id": "unexpected-field", "reply": '{"mentions": [], "injection_suspected": false, "x": 1}'},
    {
        "id": "paraphrased-quote",
        "reply": a_statement_reply([a_mention(quote="I have never had an accident.")]),
    },
    {
        # "" is inside every string, so it would pass a plain substring check.
        "id": "empty-quote",
        "reply": a_statement_reply([a_mention(quote="")]),
    },
    {
        "id": "invented-quote",
        "reply": a_statement_reply([a_mention(topic="violation", quote="one speeding ticket")]),
    },
]


def _form(**sections):
    return parse_application(an_application_form(**sections))


def _run(form=None, reply=None, **llm_options):
    llm = stub_llm(reply or a_statement_reply(), **llm_options)
    return intake_agent(form or _form(), llm=llm)


def _prompt(form=None, feedback=()):
    llm = RecordingLLM(a_statement_reply())
    intake_agent(form or _form(), llm=llm, feedback=feedback)
    return llm.prompts[0]


# ---------- facts come from the form, by code ----------


def test_intake_agent_takes_annual_mileage_from_the_form():
    form = _form(vehicle=a_form_section("vehicle", annual_mileage=18500))

    assert _run(form).annual_mileage == 18500


def test_intake_agent_takes_vehicle_year_from_the_form():
    form = _form(vehicle=a_form_section("vehicle", year=2019))

    assert _run(form).vehicle.year == 2019


def test_intake_agent_takes_licence_number_from_the_form():
    form = _form(license=a_form_section("license", number="Z9876543"))

    assert _run(form).license_number == "Z9876543"


def test_intake_agent_takes_licensed_since_from_the_form():
    form = _form(license=a_form_section("license", licensed_since="2010-03-01"))

    assert str(_run(form).licensed_since) == "2010-03-01"


def test_intake_agent_takes_disclosed_accidents_from_the_form():
    form = _form(disclosures=a_form_section("disclosures", accidents_5y=2))

    assert _run(form).disclosed_accidents_5y == 2


def test_intake_agent_blank_licence_number_is_listed_missing():
    form = _form(license=a_form_section("license", number=None))

    assert _run(form).missing_fields == ["license_number"]


def test_intake_agent_blank_vin_is_listed_missing_by_dotted_name():
    form = _form(vehicle=a_form_section("vehicle", vin=None))

    assert _run(form).missing_fields == ["vehicle.vin"]


# ---------- the model reads only the statement ----------


def test_intake_agent_prompt_wraps_statement_in_tags():
    form = _form(statement="Clean record.")

    assert "<statement>\nClean record.\n</statement>" in _prompt(form)


@pytest.mark.parametrize("identifier", IDENTIFIERS)
def test_intake_agent_prompt_contains_no_identifier(identifier):
    assert identifier not in _prompt()


def test_intake_agent_prompt_includes_feedback_reason():
    prompt = _prompt(feedback=["mentions.0.quote: not found in the statement"])

    assert "mentions.0.quote: not found in the statement" in prompt


# ---------- what the model found, checked by code ----------


def test_intake_agent_keeps_a_mention_with_an_exact_quote():
    proposal = _run(reply=a_statement_reply([a_mention(quote="No accidents.")]))

    assert [mention.quote for mention in proposal.statement_mentions] == ["No accidents."]


def test_intake_agent_keeps_the_injection_flag():
    assert _run(reply=a_statement_reply(injection_suspected=True)).injection_suspected is True


@pytest.mark.parametrize("case", INVALID_REPLIES, ids=lambda c: c["id"])
def test_intake_agent_invalid_reply_raises_invalid_llm_output(case):
    with pytest.raises(InvalidLLMOutput):
        _run(reply=case["reply"])


def test_intake_agent_quote_error_names_the_quote():
    # The gatekeeper sends this back as feedback, so it must say which quote is wrong.
    reply = a_statement_reply([a_mention(quote="I have never had an accident.")])

    with pytest.raises(InvalidLLMOutput, match="I have never had an accident"):
        _run(reply=reply)


def test_intake_agent_reply_in_json_code_fence_is_parsed():
    reply = "```json\n" + a_statement_reply(injection_suspected=True) + "\n```"

    assert _run(reply=reply).injection_suspected is True


def test_intake_agent_records_token_usage_from_llm():
    assert _run(input_tokens=321).input_tokens == 321
