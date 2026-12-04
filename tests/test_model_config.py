"""Model config: which model each agent calls, its fallback, timeout and effort, and every price.

One file, config/models.toml, so the tracer's costs, the cost report and the clients the
pipeline builds all read the same numbers. It is checked when loaded: an agent without a
tier, a model without a price or a fallback that is the primary itself stops the run before
any call is paid for. Prices record when and where they were checked.
"""

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.builders import a_model_config, a_model_config_with, a_model_config_without
from underwriting.model_config import (
    MissingAPIKey,
    llm_for,
    load_model_config,
    parse_model_config,
    prices,
    require_api_key,
)

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.toml"
PRICING_PAGE = "https://platform.claude.com/docs/en/about-claude/pricing"

INVALID_CONFIGS = [
    {"id": "agent-on-unknown-tier", "config": a_model_config_with("agents.intake", "medium")},
    {"id": "agent-missing", "config": a_model_config_without("agents.recommendation")},
    {"id": "unknown-agent", "config": a_model_config_with("agents.underwriter", "fast")},
    {"id": "primary-unpriced", "config": a_model_config_with("tiers.fast.primary", "fake-haiku")},
    {"id": "fallback-unpriced", "config": a_model_config_with("tiers.strong.fallback", "nope")},
    {
        "id": "fallback-is-primary",
        "config": a_model_config_with("tiers.fast.fallback", "fake-sonnet"),
    },
    {"id": "unknown-effort", "config": a_model_config_with("tiers.fast.effort", "turbo")},
    {"id": "zero-timeout", "config": a_model_config_with("tiers.fast.timeout_s", 0)},
    {
        "id": "negative-price",
        "config": a_model_config_with("models.fake-opus.input_per_mtok", -4.0),
    },
    {"id": "free-output", "config": a_model_config_with("models.fake-opus.output_per_mtok", 0)},
    {
        # "disabled" is a 400 on Sonnet 5.5: catch it here, not on the first paid call.
        "id": "thinking-disabled",
        "config": a_model_config_with("models.fake-sonnet.thinking", "disabled"),
    },
    {"id": "unknown-model-field", "config": a_model_config_with("models.fake-opus.tier", "x")},
    {"id": "zero-max-tokens", "config": a_model_config_with("models.fake-opus.max_tokens", 0)},
    {"id": "no-checked-on", "config": a_model_config_without("pricing.checked_on")},
    {"id": "checked-on-not-a-date", "config": a_model_config_with("pricing.checked_on", "lately")},
    {"id": "no-source", "config": a_model_config_without("pricing.source")},
    {"id": "source-not-a-url", "config": a_model_config_with("pricing.source", "the docs")},
    {"id": "batch-discount-over-1", "config": a_model_config_with("pricing.batch_discount", 1.5)},
]

# The models each agent calls in the real config. Cheap and quick for reading forms and
# records; the strongest model for scoring and the decision, each falling back to the other.
REPO_TIERS = [
    {"agent": "intake", "primary": "claude-sonnet-5-5", "fallback": "claude-opus-5-5"},
    {"agent": "enrichment", "primary": "claude-sonnet-5-5", "fallback": "claude-opus-5-5"},
    {"agent": "risk_scoring", "primary": "claude-opus-5-5", "fallback": "claude-sonnet-5-5"},
    {"agent": "recommendation", "primary": "claude-opus-5-5", "fallback": "claude-sonnet-5-5"},
]


class _ClientFactory:
    """Stands in for anthropic_client: records each timeout and returns a fresh marker object."""

    def __init__(self):
        self.timeouts = []

    def __call__(self, *, timeout):
        self.timeouts.append(timeout)
        return object()


def _llm(agent):
    return llm_for(agent, parse_model_config(a_model_config()), make_client=_ClientFactory())


# ---------- parse_model_config ----------


def test_parse_model_config_reads_the_date_prices_were_checked():
    assert parse_model_config(a_model_config()).pricing.checked_on == date(2026, 12, 4)


@pytest.mark.parametrize("case", INVALID_CONFIGS, ids=lambda c: c["id"])
def test_parse_model_config_rejects_invalid_config(case):
    with pytest.raises(ValidationError):
        parse_model_config(case["config"])


def test_parse_model_config_error_names_the_unpriced_model():
    config = a_model_config_with("tiers.fast.primary", "fake-haiku")

    with pytest.raises(ValidationError, match="fake-haiku"):
        parse_model_config(config)


# ---------- prices ----------


def test_prices_maps_each_model_to_input_and_output_price():
    # The shape Tracer(prices=...) takes: $ per million tokens.
    expected = {"fake-sonnet": (2.0, 10.0), "fake-opus": (4.0, 20.0)}

    assert prices(parse_model_config(a_model_config())) == expected


# ---------- llm_for: the client an agent calls ----------


@pytest.mark.parametrize(
    ("agent", "model"),
    [("intake", "fake-sonnet"), ("risk_scoring", "fake-opus")],
)
def test_llm_for_primary_is_the_tier_primary(agent, model):
    assert _llm(agent).primary.model == model


@pytest.mark.parametrize(
    ("agent", "model"),
    [("intake", "fake-opus"), ("risk_scoring", "fake-sonnet")],
)
def test_llm_for_fallback_is_the_tier_fallback(agent, model):
    assert _llm(agent).fallback.model == model


def test_llm_for_primary_uses_the_tier_effort():
    assert _llm("risk_scoring").primary.effort == "medium"


def test_llm_for_fallback_uses_the_tier_effort_too():
    # The fallback stands in for the primary, so it is asked to work just as hard.
    assert _llm("risk_scoring").fallback.effort == "medium"


def test_llm_for_uses_the_model_max_tokens():
    assert _llm("intake").fallback.max_tokens == 4096


def test_llm_for_turns_thinking_off_where_the_model_sets_it():
    assert _llm("intake").primary.thinking == {"type": "between_tools"}


def test_llm_for_leaves_thinking_unset_where_the_model_has_none():
    # Opus 5.5 always thinks; sending a thinking setting would only risk a 400.
    assert _llm("intake").fallback.thinking is None


@pytest.mark.parametrize(("agent", "timeout"), [("intake", 30), ("risk_scoring", 60)])
def test_llm_for_builds_the_client_with_the_tier_timeout(agent, timeout):
    factory = _ClientFactory()

    llm_for(agent, parse_model_config(a_model_config()), make_client=factory)

    assert factory.timeouts == [timeout]


def test_llm_for_primary_and_fallback_share_one_client():
    llm = _llm("intake")

    assert llm.primary.client is llm.fallback.client


def test_llm_for_wraps_primary_and_fallback_separately():
    # The tracer records one span per attempt, so it must sit beneath the retries.
    config = parse_model_config(a_model_config())

    llm = llm_for(
        "intake",
        config,
        make_client=_ClientFactory(),
        wrap=lambda client, *, fallback: (client.model, fallback),
    )

    assert (llm.primary, llm.fallback) == (("fake-sonnet", False), ("fake-opus", True))


def test_llm_for_unknown_agent_raises_key_error():
    with pytest.raises(KeyError, match="underwriter"):
        _llm("underwriter")


# ---------- require_api_key: checked before the first paid call ----------


@pytest.mark.parametrize("environ", [{}, {"ANTHROPIC_API_KEY": ""}, {"ANTHROPIC_API_KEY": "  "}])
def test_require_api_key_without_a_key_raises(environ):
    with pytest.raises(MissingAPIKey):
        require_api_key(environ)


def test_require_api_key_error_says_where_to_put_the_key():
    with pytest.raises(MissingAPIKey, match=r"ANTHROPIC_API_KEY.*\.env"):
        require_api_key({})


def test_require_api_key_with_a_key_returns_none():
    assert require_api_key({"ANTHROPIC_API_KEY": "sk-ant-test"}) is None


# ---------- config/models.toml ----------


def test_repo_config_loads():
    assert load_model_config(REPO_CONFIG).agents.keys() == {
        "intake",
        "enrichment",
        "risk_scoring",
        "recommendation",
    }


@pytest.mark.parametrize("case", REPO_TIERS, ids=lambda c: c["agent"])
def test_repo_config_agent_models(case):
    llm = llm_for(case["agent"], load_model_config(REPO_CONFIG), make_client=_ClientFactory())

    assert (llm.primary.model, llm.fallback.model) == (case["primary"], case["fallback"])


def test_repo_config_prices_match_the_pricing_page():
    # Checked against PRICING_PAGE on the date in the file; change both together.
    expected = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}

    assert prices(load_model_config(REPO_CONFIG)) == expected


def test_repo_config_names_the_pricing_page_as_source():
    assert str(load_model_config(REPO_CONFIG).pricing.source) == PRICING_PAGE


def test_repo_config_batch_discount_is_half():
    # The Message Batches API bills every token at 50% of the standard price.
    assert load_model_config(REPO_CONFIG).pricing.batch_discount == 0.5
