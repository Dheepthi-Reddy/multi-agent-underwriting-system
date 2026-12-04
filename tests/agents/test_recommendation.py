"""recommendation_agent: knock-outs deny in code; otherwise the model proposes and code decides.

The model sees the risk result, the facts with their statuses, the conflicts and the refer rules
that fired, and proposes approve, deny or refer with a rationale citing fact and rule ids.
Code checks the cites, then applies precedence: an approve becomes refer when a refer rule fired
or the band is high. Code never changes a decision to approve.
"""

import pytest

from tests.builders import (
    a_conflict,
    a_recommendation_reply,
    a_recommendation_view,
    a_rulebook,
)
from underwriting.agents.recommendation import recommendation_agent
from underwriting.llm import InvalidLLMOutput
from underwriting.llm.fake import RecordingLLM, exploding_llm, stub_llm
from underwriting.rulebook import parse_rulebook

CONFLICT = {"conflicts": [a_conflict()]}

INVALID_REPLIES = [
    {"id": "unknown-decision", "reply": a_recommendation_reply(decision="maybe")},
    {"id": "no-cites", "reply": a_recommendation_reply(cites=[])},
    {"id": "cites-unknown-fact", "reply": a_recommendation_reply(cites=["gender"])},
    {"id": "cites-a-rule-that-did-not-fire", "reply": a_recommendation_reply(cites=["RF-1"])},
    {
        # A deny must rest on facts: rule ids alone do not say what the applicant did.
        "id": "deny-citing-no-fact",
        "reply": a_recommendation_reply(decision="deny", cites=["RF-2"]),
        "view": CONFLICT,
    },
    {"id": "sets-its-own-rules", "reply": '{"decision": "approve", "rationale": "x", '
                                          '"cites": ["driver_age"], "rules": []}'},
    {"id": "not-json", "reply": "Approve."},
]  # fmt: skip


def _rulebook():
    return parse_rulebook(a_rulebook())


def _run(reply=None, view=None, **llm_options):
    llm = stub_llm(reply or a_recommendation_reply(), **llm_options)
    return recommendation_agent(
        a_recommendation_view(**(view or {})), llm=llm, rulebook=_rulebook()
    )


def _recorded(view=None, feedback=()):
    llm = RecordingLLM(a_recommendation_reply(decision="refer"))
    recommendation_agent(
        a_recommendation_view(**(view or {})), llm=llm, rulebook=_rulebook(), feedback=feedback
    )
    return llm


# ---------- knock-outs: denied by code, no model call ----------


def test_recommendation_agent_knock_out_denies_without_a_model_call():
    llm = exploding_llm("recommendation model called for a knocked-out case")
    view = a_recommendation_view(license_status="suspended")

    proposal = recommendation_agent(view, llm=llm, rulebook=_rulebook())

    assert (proposal.decision, proposal.rules) == ("deny", ["KO-1"])


def test_recommendation_agent_knock_out_cites_the_fact():
    view = a_recommendation_view(major_violations_5y=1)

    proposal = recommendation_agent(view, llm=exploding_llm("no call"), rulebook=_rulebook())

    assert proposal.cites == ["major_violations_5y"]


def test_recommendation_agent_knock_out_uses_no_tokens():
    view = a_recommendation_view(major_violations_5y=1)

    proposal = recommendation_agent(view, llm=exploding_llm("no call"), rulebook=_rulebook())

    assert (proposal.input_tokens, proposal.model_decision) == (0, None)


def test_recommendation_agent_knock_out_needs_no_score():
    view = a_recommendation_view(major_violations_5y=1, score=None, band=None)

    proposal = recommendation_agent(view, llm=exploding_llm("no call"), rulebook=_rulebook())

    assert proposal.decision == "deny"


def test_recommendation_agent_unscored_case_without_a_knock_out_raises_value_error():
    # Only a knock-out may skip risk scoring; anything else unscored is a pipeline bug.
    view = a_recommendation_view(score=None, band=None)

    with pytest.raises(ValueError, match="no knock-out fired"):
        recommendation_agent(view, llm=exploding_llm("no call"), rulebook=_rulebook())


# ---------- the model proposes, code decides ----------


def test_recommendation_agent_approves_a_clean_low_risk_case():
    assert _run().decision == "approve"


def test_recommendation_agent_refer_rule_turns_approve_into_refer():
    proposal = _run(view=CONFLICT)

    assert (proposal.decision, proposal.rules) == ("refer", ["RF-2"])


def test_recommendation_agent_keeps_the_model_decision_when_code_overrides_it():
    # The audit trail shows what the model said, not only what code decided.
    assert _run(view=CONFLICT).model_decision == "approve"


def test_recommendation_agent_high_band_approve_becomes_refer_under_rf_5():
    proposal = _run(view={"band": "high", "score": 75})

    assert (proposal.decision, proposal.rules) == ("refer", ["RF-5"])


def test_recommendation_agent_keeps_a_deny_that_cites_facts():
    reply = a_recommendation_reply(decision="deny", cites=["at_fault_claims_5y"])

    assert _run(reply=reply, view={"band": "high", "score": 80}).decision == "deny"


def test_recommendation_agent_keeps_a_refer():
    assert _run(reply=a_recommendation_reply(decision="refer")).decision == "refer"


def test_recommendation_agent_keeps_the_rationale():
    reply = a_recommendation_reply(rationale="Clean 22-year record, low score.")

    assert _run(reply=reply).rationale == "Clean 22-year record, low score."


def test_recommendation_agent_accepts_a_cite_of_a_rule_that_fired():
    reply = a_recommendation_reply(decision="refer", cites=["RF-2", "disclosed_accidents_5y"])

    assert _run(reply=reply, view=CONFLICT).cites == ["RF-2", "disclosed_accidents_5y"]


@pytest.mark.parametrize("case", INVALID_REPLIES, ids=lambda c: c["id"])
def test_recommendation_agent_invalid_reply_raises_invalid_llm_output(case):
    with pytest.raises(InvalidLLMOutput):
        _run(reply=case["reply"], view=case.get("view"))


def test_recommendation_agent_unknown_cite_error_names_it():
    with pytest.raises(InvalidLLMOutput, match="gender"):
        _run(reply=a_recommendation_reply(cites=["gender"]))


# ---------- the prompt ----------


def test_recommendation_agent_prompt_lists_the_refer_rules_that_fired():
    assert "RF-2" in _recorded(view=CONFLICT).prompts[0]


def test_recommendation_agent_prompt_shows_the_band():
    assert '"band": "high"' in _recorded(view={"band": "high", "score": 75}).prompts[0]


def test_recommendation_agent_system_prompt_is_the_same_for_every_case():
    assert _recorded().systems[0] == _recorded(view=CONFLICT).systems[0]


def test_recommendation_agent_prompt_includes_feedback_reason():
    llm = _recorded(feedback=["cites: gender is not a fact in the case"])

    assert "cites: gender is not a fact in the case" in llm.prompts[0]


def test_recommendation_agent_records_token_usage_from_llm():
    assert _run(input_tokens=905).input_tokens == 905
