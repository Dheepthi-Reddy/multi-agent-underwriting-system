"""risk_scoring_agent: code decides which factors apply, the model weighs them, code checks.

The model sees the risk view and the factors that apply, and returns a weight within each
factor's range with the facts it cites. Code rejects a factor that does not apply, a weight
out of range or a cited fact that is not in the view; adds any factor the model left out at
its maximum weight; then sums the score (capped at 100) and assigns the band.
These tests use the builders' rulebook: young_driver (driver_age < 25, 15-25) and
sports_car (vehicle_body_type in ["sports"], 10-20).
"""

import pytest

from tests.builders import (
    a_risk_reply,
    a_risk_view,
    a_rulebook,
    a_rulebook_with,
    a_scored_factor,
)
from underwriting.agents.risk_scoring import MISSED_BY_MODEL, risk_scoring_agent
from underwriting.llm import InvalidLLMOutput
from underwriting.llm.fake import RecordingLLM, exploding_llm, stub_llm
from underwriting.rulebook import parse_rulebook

YOUNG = {"driver_age": 22}
YOUNG_IN_A_SPORTS_CAR = {"driver_age": 22, "vehicle_body_type": "sports"}
SPORTS = a_scored_factor(factor="sports_car", weight=15, cites=["vehicle_body_type"])

# Replies code must reject, for a 22-year-old in a sedan (only young_driver applies).
INVALID_REPLIES = [
    {"id": "factor-that-does-not-apply", "factors": [a_scored_factor(), SPORTS]},
    {"id": "unknown-factor", "factors": [a_scored_factor(factor="credit_score")]},
    {"id": "weight-below-range", "factors": [a_scored_factor(weight=14)]},
    {"id": "weight-above-range", "factors": [a_scored_factor(weight=26)]},
    {"id": "cites-unknown-fact", "factors": [a_scored_factor(cites=["driver_age", "gender"])]},
    {
        # The factor's own fact must be among the cites: it is why the factor applies.
        "id": "cites-without-the-condition-fact",
        "factors": [a_scored_factor(cites=["years_licensed"])],
    },
    {"id": "no-cites", "factors": [a_scored_factor(cites=[])]},
    {"id": "same-factor-twice", "factors": [a_scored_factor(), a_scored_factor()]},
]


def _rulebook():
    return parse_rulebook(a_rulebook())


def _run(view=None, factors=(), rulebook=None, **llm_options):
    llm = stub_llm(a_risk_reply(factors), **llm_options)
    return risk_scoring_agent(
        a_risk_view(**(view or YOUNG)), llm=llm, rulebook=rulebook or _rulebook()
    )


def _recorded(view=None, feedback=()):
    """Run with a RecordingLLM that weighs young_driver at 20; return the LLM."""
    llm = RecordingLLM(a_risk_reply([a_scored_factor()]))
    risk_scoring_agent(
        a_risk_view(**(view or YOUNG)), llm=llm, rulebook=_rulebook(), feedback=feedback
    )
    return llm


# ---------- code sums the score and assigns the band ----------


def test_risk_scoring_agent_score_is_the_sum_of_weights():
    proposal = _run(view=YOUNG_IN_A_SPORTS_CAR, factors=[a_scored_factor(weight=20), SPORTS])

    assert proposal.score == 35


def test_risk_scoring_agent_band_comes_from_the_score():
    assert _run(factors=[a_scored_factor(weight=20)]).band == "low"


def test_risk_scoring_agent_score_is_capped_at_100():
    rulebook = a_rulebook_with("factors.young_driver.weight", [60, 70])
    rulebook["factors"]["sports_car"]["weight"] = [40, 50]
    factors = [a_scored_factor(weight=70), {**SPORTS, "weight": 50}]

    proposal = _run(
        view=YOUNG_IN_A_SPORTS_CAR, factors=factors, rulebook=parse_rulebook(rulebook)
    )

    assert (proposal.score, proposal.band) == (100, "high")


def test_risk_scoring_agent_keeps_the_model_weight_and_reason():
    factor = a_scored_factor(weight=24, reason="22, licensed for 4 years.")

    proposal = _run(factors=[factor])

    assert (proposal.factors[0].weight, proposal.factors[0].reason) == (24, factor["reason"])


# ---------- nothing applies: no model call ----------


def test_risk_scoring_agent_with_no_factors_makes_no_model_call():
    # Nothing to weigh, so nothing to pay for: code scores the case on its own.
    llm = exploding_llm("risk model called for a case with no factors")

    proposal = risk_scoring_agent(a_risk_view(), llm=llm, rulebook=_rulebook())

    assert (proposal.score, proposal.band) == (0, "low")


def test_risk_scoring_agent_with_no_factors_uses_no_tokens():
    proposal = risk_scoring_agent(a_risk_view(), llm=exploding_llm("no call"), rulebook=_rulebook())

    assert proposal.input_tokens + proposal.output_tokens == 0


# ---------- a factor the model left out ----------


def test_risk_scoring_agent_adds_a_missed_factor_at_its_maximum_weight():
    # Leaving a factor out would understate the risk; the cautious weight is the highest.
    assert _run(factors=[]).factors[0].weight == 25


def test_risk_scoring_agent_missed_factor_cites_its_condition_fact():
    assert _run(factors=[]).factors[0].cites == ["driver_age"]


def test_risk_scoring_agent_missed_factor_says_code_added_it():
    assert _run(factors=[]).factors[0].reason == MISSED_BY_MODEL


def test_risk_scoring_agent_lists_factors_in_rulebook_order():
    # The model answered sports_car first; the proposal follows the rulebook.
    proposal = _run(view=YOUNG_IN_A_SPORTS_CAR, factors=[SPORTS, a_scored_factor()])

    assert [factor.factor for factor in proposal.factors] == ["young_driver", "sports_car"]


# ---------- code checks the reply ----------


@pytest.mark.parametrize("case", INVALID_REPLIES, ids=lambda c: c["id"])
def test_risk_scoring_agent_invalid_reply_raises_invalid_llm_output(case):
    with pytest.raises(InvalidLLMOutput):
        _run(factors=case["factors"])


def test_risk_scoring_agent_weight_error_names_the_factor_and_range():
    with pytest.raises(InvalidLLMOutput, match=r"young_driver.*15.*25"):
        _run(factors=[a_scored_factor(weight=30)])


def test_risk_scoring_agent_rejects_a_score_set_by_the_model():
    # The score is code's to compute: a reply that sets one has an unknown key.
    text = '{"factors": [], "score": 5}'

    with pytest.raises(InvalidLLMOutput):
        risk_scoring_agent(a_risk_view(**YOUNG), llm=stub_llm(text), rulebook=_rulebook())


def test_risk_scoring_agent_reply_not_json_raises_invalid_llm_output():
    llm = stub_llm("Moderate risk.")

    with pytest.raises(InvalidLLMOutput):
        risk_scoring_agent(a_risk_view(**YOUNG), llm=llm, rulebook=_rulebook())


# ---------- the prompt ----------


def test_risk_scoring_agent_prompt_lists_the_factor_that_applies():
    assert "young_driver" in _recorded().prompts[0]


def test_risk_scoring_agent_prompt_leaves_out_a_factor_that_does_not_apply():
    assert "sports_car" not in _recorded().prompts[0]


def test_risk_scoring_agent_prompt_shows_each_fact_status():
    # The model must know a fact is disputed, not just its value.
    llm = RecordingLLM(a_risk_reply([a_scored_factor()]))
    view = a_risk_view(statuses={"vehicle_age": "conflicting"}, **YOUNG)

    risk_scoring_agent(view, llm=llm, rulebook=_rulebook())

    assert "conflicting" in llm.prompts[0]


def test_risk_scoring_agent_system_prompt_holds_the_whole_catalogue():
    system = _recorded().systems[0]

    assert ("young_driver" in system, "sports_car" in system) == (True, True)


def test_risk_scoring_agent_system_prompt_is_the_same_for_every_case():
    # The same system prompt for every case is what lets the API cache it.
    young, sports = _recorded(view=YOUNG), _recorded(view=YOUNG_IN_A_SPORTS_CAR)

    assert young.systems[0] == sports.systems[0]


def test_risk_scoring_agent_prompt_includes_feedback_reason():
    llm = _recorded(feedback=["young_driver: weight 30 is outside 15-25"])

    assert "young_driver: weight 30 is outside 15-25" in llm.prompts[0]


def test_risk_scoring_agent_records_token_usage_from_llm():
    assert _run(factors=[a_scored_factor()], input_tokens=812).input_tokens == 812
