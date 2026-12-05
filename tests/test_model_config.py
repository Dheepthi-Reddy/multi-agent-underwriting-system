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

from tests.builders import (
    a_model_config,
    a_model_config_with,
    a_model_config_with_azure_last_resort,
    a_model_config_with_last_resort,
    a_model_config_without,
)
from underwriting.gatekeeper import MAX_RUNS
from underwriting.llm.openai_adapter import OpenAILLM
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
AZURE_PRICING_PAGE = "https://azure.microsoft.com/en-us/pricing/details/azure-openai/"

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
    {"id": "no-source", "config": a_model_config_without("providers.anthropic.pricing_source")},
    {
        "id": "source-not-a-url",
        "config": a_model_config_with("providers.anthropic.pricing_source", "the docs"),
    },
    {"id": "no-api-key-env", "config": a_model_config_without("providers.anthropic.api_key_env")},
    {
        "id": "blank-api-key-env",
        "config": a_model_config_with("providers.anthropic.api_key_env", " "),
    },
    {"id": "unknown-provider-section", "config": a_model_config_with("providers.acme", {})},
    {
        # fake-opus says openai, but no openai provider is configured: no key, no source.
        "id": "model-provider-not-configured",
        "config": a_model_config_with("models.fake-opus.provider", "openai"),
    },
    {"id": "no-retry", "config": a_model_config_without("retry")},
    {"id": "zero-attempts", "config": a_model_config_with("retry.primary_attempts", 0)},
    {"id": "zero-backoff", "config": a_model_config_with("retry.backoff_base_s", 0)},
    {"id": "zero-runs-per-step", "config": a_model_config_with("retry.runs_per_step", 0)},
    {"id": "unknown-retry-field", "config": a_model_config_with("retry.jitter", True)},
    {"id": "batch-discount-over-1", "config": a_model_config_with("pricing.batch_discount", 1.5)},
    {
        "id": "last-resort-unpriced",
        "config": a_model_config_with_last_resort("tiers.fast.last_resort", "nope"),
    },
    {
        "id": "last-resort-is-primary",
        "config": a_model_config_with_last_resort("tiers.fast.last_resort", "fake-sonnet"),
    },
    {
        "id": "last-resort-is-fallback",
        "config": a_model_config_with_last_resort("tiers.fast.last_resort", "fake-opus"),
    },
    {
        "id": "unknown-provider",
        "config": a_model_config_with_last_resort("models.fake-gpt.provider", "acme"),
    },
    {
        # "between_tools" is an Anthropic setting; OpenAI has no such parameter.
        "id": "thinking-on-openai-model",
        "config": a_model_config_with_last_resort("models.fake-gpt.thinking", "between_tools"),
    },
    {
        # Azure has no default endpoint: each resource has its own.
        "id": "azure-without-endpoint-variable",
        "config": a_model_config_with_azure_last_resort(
            "providers.azure_openai.base_url_env", None
        ),
    },
    {
        "id": "blank-deployment",
        "config": a_model_config_with_azure_last_resort("models.fake-azure-gpt.deployment", " "),
    },
]

# The models each agent calls in the real config. Cheap and quick for reading forms and
# records; the strongest model for scoring and the decision, each falling back to the other.
REPO_TIERS = [
    {"agent": "intake", "primary": "claude-sonnet-5-5", "fallback": "claude-opus-5-5"},
    {"agent": "enrichment", "primary": "claude-sonnet-5-5", "fallback": "claude-opus-5-5"},
    {"agent": "risk_scoring", "primary": "claude-opus-5-5", "fallback": "claude-sonnet-5-5"},
    {"agent": "recommendation", "primary": "claude-opus-5-5", "fallback": "claude-sonnet-5-5"},
]
# Every agent's last resort, after both Claude models: another vendor, so an Anthropic-wide
# outage still ends in a decision rather than an escalation. A Global Standard deployment on
# Azure OpenAI, named after its model.
REPO_LAST_RESORT = "gpt-6-sol"


class _ClientFactory:
    """Stands in for anthropic_client / openai_client: records each call's timeout and key
    variable, and returns a fresh marker object."""

    def __init__(self):
        self.timeouts = []
        self.key_envs = []
        self.base_url_envs = []

    def __call__(self, *, timeout, api_key_env, base_url_env=None):
        self.timeouts.append(timeout)
        self.key_envs.append(api_key_env)
        self.base_url_envs.append(base_url_env)
        return object()


def _llm(agent):
    return llm_for(agent, parse_model_config(a_model_config()), make_client=_ClientFactory())


def _llm_with_last_resort(agent, openai_factory=None, **options):
    return llm_for(
        agent,
        parse_model_config(a_model_config_with_last_resort()),
        make_client=_ClientFactory(),
        make_openai_client=openai_factory or _ClientFactory(),
        **options,
    )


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


# ---------- llm_for: the last resort, on another vendor ----------


def test_parse_model_config_openai_model_needs_the_openai_provider():
    config = a_model_config_with_last_resort()
    del config["providers"]["openai"]

    with pytest.raises(ValidationError, match="openai"):
        parse_model_config(config)


def test_parse_model_config_model_provider_defaults_to_anthropic():
    assert parse_model_config(a_model_config()).models["fake-opus"].provider == "anthropic"


def test_llm_for_last_resort_is_an_openai_llm():
    assert isinstance(_llm_with_last_resort("intake").last_resort, OpenAILLM)


def test_llm_for_last_resort_is_the_tier_last_resort():
    assert _llm_with_last_resort("intake").last_resort.model == "fake-gpt"


def test_llm_for_last_resort_uses_the_tier_effort():
    assert _llm_with_last_resort("risk_scoring").last_resort.effort == "medium"


def test_llm_for_last_resort_uses_the_model_max_tokens():
    assert _llm_with_last_resort("intake").last_resort.max_tokens == 8192


@pytest.mark.parametrize(("agent", "timeout"), [("intake", 30), ("risk_scoring", 60)])
def test_llm_for_builds_the_openai_client_with_the_tier_timeout(agent, timeout):
    factory = _ClientFactory()

    _llm_with_last_resort(agent, openai_factory=factory)

    assert factory.timeouts == [timeout]


def test_llm_for_without_last_resort_has_none():
    assert _llm("intake").last_resort is None


def test_llm_for_without_last_resort_builds_no_openai_client():
    # No OpenAI model configured: no OpenAI client, so no OPENAI_API_KEY is needed.
    factory = _ClientFactory()

    llm_for(
        "intake",
        parse_model_config(a_model_config()),
        make_client=_ClientFactory(),
        make_openai_client=factory,
    )

    assert factory.timeouts == []


def test_llm_for_wraps_the_last_resort_as_a_fallback():
    # The tracer marks it as a fallback; the drill's "all" mode times it out too.
    llm = _llm_with_last_resort("intake", wrap=lambda client, *, fallback: (client.model, fallback))

    assert llm.last_resort == ("fake-gpt", True)


def test_llm_for_gives_the_anthropic_client_its_key_variable():
    factory = _ClientFactory()

    llm_for("intake", parse_model_config(a_model_config()), make_client=factory)

    assert factory.key_envs == ["ANTHROPIC_API_KEY"]


def test_llm_for_gives_the_openai_client_its_key_variable():
    factory = _ClientFactory()

    _llm_with_last_resort("intake", openai_factory=factory)

    assert factory.key_envs == ["OPENAI_API_KEY"]


# ---------- llm_for: an Azure OpenAI deployment as the last resort ----------


def _llm_with_azure(agent, openai_factory=None):
    return llm_for(
        agent,
        parse_model_config(a_model_config_with_azure_last_resort()),
        make_client=_ClientFactory(),
        make_openai_client=openai_factory or _ClientFactory(),
    )


def test_llm_for_azure_last_resort_is_an_openai_llm():
    # Same SDK, same Responses API: only the endpoint and the deployment differ.
    assert isinstance(_llm_with_azure("intake").last_resort, OpenAILLM)


def test_llm_for_azure_last_resort_sends_the_deployment():
    assert _llm_with_azure("intake").last_resort.deployment == "uw-gpt"


def test_llm_for_azure_last_resort_keeps_the_model_id_for_pricing():
    assert _llm_with_azure("intake").last_resort.model == "fake-azure-gpt"


def test_llm_for_gives_the_azure_client_its_key_and_endpoint_variables():
    factory = _ClientFactory()

    _llm_with_azure("intake", openai_factory=factory)

    assert (factory.key_envs, factory.base_url_envs) == (
        ["AZURE_OPENAI_API_KEY"],
        ["AZURE_OPENAI_ENDPOINT"],
    )


def test_llm_for_openai_client_gets_no_endpoint_variable():
    factory = _ClientFactory()

    _llm_with_last_resort("intake", openai_factory=factory)

    assert factory.base_url_envs == [None]


def test_llm_for_takes_primary_attempts_from_config():
    config = parse_model_config(a_model_config_with("retry.primary_attempts", 5))

    assert llm_for("intake", config, make_client=_ClientFactory()).attempts == 5


def test_llm_for_takes_backoff_from_config():
    config = parse_model_config(a_model_config_with("retry.backoff_base_s", 2.0))

    assert llm_for("intake", config, make_client=_ClientFactory()).base_delay == 2.0


def test_llm_for_unknown_agent_raises_key_error():
    with pytest.raises(KeyError, match="underwriter"):
        _llm("underwriter")


# ---------- require_api_key: checked before the first paid call ----------


ANTHROPIC_ONLY = parse_model_config(a_model_config())


@pytest.mark.parametrize("environ", [{}, {"ANTHROPIC_API_KEY": ""}, {"ANTHROPIC_API_KEY": "  "}])
def test_require_api_key_without_a_key_raises(environ):
    with pytest.raises(MissingAPIKey):
        require_api_key(environ, ANTHROPIC_ONLY)


def test_require_api_key_error_says_where_to_put_the_key():
    with pytest.raises(MissingAPIKey, match=r"ANTHROPIC_API_KEY.*\.env"):
        require_api_key({}, ANTHROPIC_ONLY)


def test_require_api_key_with_a_key_returns_none():
    assert require_api_key({"ANTHROPIC_API_KEY": "sk-ant-test"}, ANTHROPIC_ONLY) is None


def test_require_api_key_reads_the_variable_named_in_config():
    config = parse_model_config(
        a_model_config_with("providers.anthropic.api_key_env", "TEAM_CLAUDE_KEY")
    )

    assert require_api_key({"TEAM_CLAUDE_KEY": "sk-ant-test"}, config) is None


@pytest.mark.parametrize("value", [None, "", "  "], ids=["missing", "empty", "blank"])
def test_require_api_key_openai_model_configured_without_openai_key_raises(value):
    environ = {"ANTHROPIC_API_KEY": "sk-ant-test"}
    if value is not None:
        environ["OPENAI_API_KEY"] = value
    config = parse_model_config(a_model_config_with_last_resort())

    with pytest.raises(MissingAPIKey):
        require_api_key(environ, config)


def test_require_api_key_openai_error_says_where_to_put_the_key():
    config = parse_model_config(a_model_config_with_last_resort())

    with pytest.raises(MissingAPIKey, match=r"OPENAI_API_KEY.*\.env"):
        require_api_key({"ANTHROPIC_API_KEY": "sk-ant-test"}, config)


def test_require_api_key_openai_model_with_both_keys_returns_none():
    environ = {"ANTHROPIC_API_KEY": "sk-ant-test", "OPENAI_API_KEY": "sk-test"}
    config = parse_model_config(a_model_config_with_last_resort())

    assert require_api_key(environ, config) is None


AZURE = parse_model_config(a_model_config_with_azure_last_resort())
AZURE_ENVIRON = {
    "ANTHROPIC_API_KEY": "sk-ant-test",
    "AZURE_OPENAI_API_KEY": "azure-test",
    "AZURE_OPENAI_ENDPOINT": "https://example-resource.openai.azure.com/openai/v1/",
}


def test_require_api_key_azure_with_key_and_endpoint_returns_none():
    assert require_api_key(AZURE_ENVIRON, AZURE) is None


@pytest.mark.parametrize("variable", ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"])
def test_require_api_key_azure_missing_variable_raises_naming_it(variable):
    environ = {k: v for k, v in AZURE_ENVIRON.items() if k != variable}

    with pytest.raises(MissingAPIKey, match=variable):
        require_api_key(environ, AZURE)


def test_require_api_key_azure_missing_endpoint_says_to_add_it_to_env():
    environ = {k: v for k, v in AZURE_ENVIRON.items() if k != "AZURE_OPENAI_ENDPOINT"}

    with pytest.raises(MissingAPIKey, match=r"AZURE_OPENAI_ENDPOINT is not set.*\.env"):
        require_api_key(environ, AZURE)


@pytest.mark.parametrize(
    "endpoint",
    ["https://example-resource.openai.azure.com/", "http://example-resource/openai/v1/"],
    ids=["no-v1-path", "not-https"],
)
def test_require_api_key_azure_endpoint_must_be_the_v1_https_route(endpoint):
    # A wrong endpoint is a 404 on the first paid attempt; catch it before any case runs.
    with pytest.raises(MissingAPIKey, match="openai/v1"):
        require_api_key({**AZURE_ENVIRON, "AZURE_OPENAI_ENDPOINT": endpoint}, AZURE)


def test_require_api_key_bad_endpoint_error_does_not_print_it():
    endpoint = "https://secret-resource.openai.azure.com/"

    with pytest.raises(MissingAPIKey) as raised:
        require_api_key({**AZURE_ENVIRON, "AZURE_OPENAI_ENDPOINT": endpoint}, AZURE)

    assert "secret-resource" not in str(raised.value)


def test_require_api_key_no_openai_model_needs_no_openai_key():
    config = parse_model_config(a_model_config())

    assert require_api_key({"ANTHROPIC_API_KEY": "sk-ant-test"}, config) is None


def test_require_api_key_still_needs_the_anthropic_key_with_an_openai_model():
    config = parse_model_config(a_model_config_with_last_resort())

    with pytest.raises(MissingAPIKey, match="ANTHROPIC_API_KEY"):
        require_api_key({"OPENAI_API_KEY": "sk-test"}, config)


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
    llm = _repo_llm(case["agent"])

    assert (llm.primary.model, llm.fallback.model) == (case["primary"], case["fallback"])


@pytest.mark.parametrize("agent", [case["agent"] for case in REPO_TIERS])
def test_repo_config_agent_last_resort(agent):
    assert _repo_llm(agent).last_resort.model == REPO_LAST_RESORT


def _repo_llm(agent):
    return llm_for(
        agent,
        load_model_config(REPO_CONFIG),
        make_client=_ClientFactory(),
        make_openai_client=_ClientFactory(),
    )


def test_repo_config_prices_match_the_pricing_page():
    # Checked against PRICING_PAGE on the date in the file; change both together.
    # gpt-6-sol: Azure Global Standard, short context, from the Azure Retail Prices API
    # (meters "6-sol ShortCo Inp/Opt Std Gl"), checked the same day.
    expected = {
        "claude-sonnet-5-5": (2.0, 10.0),
        "claude-opus-5-5": (4.0, 20.0),
        "gpt-6-sol": (2.0, 10.0),
    }

    assert prices(load_model_config(REPO_CONFIG)) == expected


def test_repo_config_names_the_pricing_page_as_source():
    source = load_model_config(REPO_CONFIG).providers["anthropic"].pricing_source

    assert str(source) == PRICING_PAGE


def test_repo_config_names_the_azure_pricing_page_as_source():
    source = load_model_config(REPO_CONFIG).providers["azure_openai"].pricing_source

    assert str(source) == AZURE_PRICING_PAGE


def test_repo_config_azure_endpoint_variable():
    assert load_model_config(REPO_CONFIG).providers["azure_openai"].base_url_env == (
        "AZURE_OPENAI_ENDPOINT"
    )


def test_repo_config_azure_deployment_name():
    assert load_model_config(REPO_CONFIG).models["gpt-6-sol"].deployment == "gpt-6-sol"


@pytest.mark.parametrize(
    ("provider", "variable"),
    [("anthropic", "ANTHROPIC_API_KEY"), ("azure_openai", "AZURE_OPENAI_API_KEY")],
)
def test_repo_config_key_variables(provider, variable):
    assert load_model_config(REPO_CONFIG).providers[provider].api_key_env == variable


def test_repo_config_retry_settings():
    # 3 attempts on the primary with 0.5 s, 1 s backoff; a step runs at most twice.
    retry = load_model_config(REPO_CONFIG).retry

    assert (retry.primary_attempts, retry.backoff_base_s, retry.runs_per_step) == (3, 0.5, 2)


def test_gatekeeper_runs_per_step_comes_from_config():
    assert MAX_RUNS == load_model_config(REPO_CONFIG).retry.runs_per_step


def test_repo_config_batch_discount_is_half():
    # The Message Batches API bills every token at 50% of the standard price.
    assert load_model_config(REPO_CONFIG).pricing.batch_discount == 0.5
