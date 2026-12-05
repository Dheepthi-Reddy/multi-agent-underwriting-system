"""Model config: which model each agent calls, its fallback and last resort, timeout and effort,
retry settings, every price, and the name of each provider's key variable.

Read from config/models.toml and checked when loaded, so a wrong setting stops the run before
any call is paid for. The tracer's costs, the cost report and the clients the pipeline builds
all read these same numbers.
"""

import tomllib
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from underwriting.llm.anthropic_adapter import AnthropicLLM, anthropic_client
from underwriting.llm.openai_adapter import OpenAILLM, openai_client
from underwriting.llm.resilient import ResilientLLM

AgentName = Literal["intake", "enrichment", "risk_scoring", "recommendation"]
AGENTS = ("intake", "enrichment", "risk_scoring", "recommendation")
ProviderName = Literal["anthropic", "openai", "azure_openai"]
MODEL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "models.toml"


class MissingAPIKey(Exception):
    """A configured provider's API key is not set: raised before the first paid call."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Pricing(_Strict):
    checked_on: date
    batch_discount: float = Field(gt=0, lt=1)


class Provider(_Strict):
    """Where a vendor's key, and for Azure its endpoint, are read from (the variables' names,
    never the values), and where its prices were checked."""

    api_key_env: str = Field(pattern=r"\S")
    base_url_env: str | None = Field(default=None, pattern=r"\S")
    pricing_source: HttpUrl


class Retry(_Strict):
    """Tries on the primary model, the first backoff wait (it doubles), and how many times the
    gatekeeper runs a step whose reply is rejected."""

    primary_attempts: PositiveInt
    backoff_base_s: PositiveFloat
    runs_per_step: PositiveInt


class Model(_Strict):
    """One model's prices in $ per million tokens, and how it is called."""

    provider: ProviderName = "anthropic"
    # Azure routes by deployment name; prices stay keyed by the model id.
    deployment: str | None = Field(default=None, pattern=r"\S")
    input_per_mtok: PositiveFloat
    output_per_mtok: PositiveFloat
    cache_read_per_mtok: PositiveFloat
    max_tokens: PositiveInt
    # "between_tools" turns thinking off on Sonnet 5.5. None sends no thinking setting at all.
    thinking: Literal["between_tools"] | None = None


class Tier(_Strict):
    primary: str
    fallback: str
    last_resort: str | None = None  # another vendor, tried once after the fallback
    effort: Literal["low", "medium", "high", "xhigh", "max"]
    timeout_s: PositiveFloat


class ModelConfig(_Strict):
    pricing: Pricing
    providers: dict[ProviderName, Provider]
    retry: Retry
    models: dict[str, Model]
    tiers: dict[str, Tier]
    agents: dict[AgentName, str]

    @model_validator(mode="after")
    def _consistent(self):
        azure = self.providers.get("azure_openai")
        if azure is not None and azure.base_url_env is None:
            raise ValueError("provider azure_openai needs base_url_env: each resource has its own")
        missing = [agent for agent in AGENTS if agent not in self.agents]
        if missing:
            raise ValueError(f"agents without a tier: {', '.join(missing)}")
        for agent, tier in self.agents.items():
            if tier not in self.tiers:
                raise ValueError(f"agent {agent} uses tier {tier!r}, which is not defined")
        for name, model in self.models.items():
            if model.provider not in self.providers:
                raise ValueError(
                    f"model {name} uses provider {model.provider}, which is not configured"
                )
            if model.thinking is not None and model.provider != "anthropic":
                raise ValueError(f"model {name}: thinking is an Anthropic setting")
        for name, tier in self.tiers.items():
            chain = _chain(tier)
            if len(set(chain)) != len(chain):
                raise ValueError(f"tier {name}: primary, fallback and last resort must differ")
            for model in chain:
                if model not in self.models:
                    raise ValueError(f"tier {name} uses {model!r}, which has no price")
        return self


def _chain(tier):
    return [model for model in (tier.primary, tier.fallback, tier.last_resort) if model]


def parse_model_config(data):
    return ModelConfig.model_validate(data)


def load_model_config(path):
    return parse_model_config(tomllib.loads(Path(path).read_text()))


def prices(config):
    """{model: (input, output)} in $ per million tokens, as Tracer(prices=...) takes it."""
    return {
        name: (model.input_per_mtok, model.output_per_mtok)
        for name, model in config.models.items()
    }


def llm_for(
    agent, config, *, make_client=anthropic_client, make_openai_client=openai_client, wrap=None
):
    """The agent's client: its tier's primary, retried, then its fallback, then its last resort.

    One SDK client per provider, built only if the tier uses that provider, so no OpenAI key
    is needed without an OpenAI model. `wrap(client, fallback=...)` wraps each model
    separately, beneath the retries, so a tracer (tracer.wrap) records every attempt.
    """
    wrap = wrap or (lambda client, *, fallback: client)
    tier = config.tiers[config.agents[agent]]
    factories = {
        "anthropic": make_client,
        "openai": make_openai_client,
        "azure_openai": make_openai_client,
    }
    clients = {}

    def build(name, *, fallback):
        model = config.models[name]
        if model.provider not in clients:
            provider = config.providers[model.provider]
            settings = {"timeout": tier.timeout_s, "api_key_env": provider.api_key_env}
            if provider.base_url_env:
                settings["base_url_env"] = provider.base_url_env
            clients[model.provider] = factories[model.provider](**settings)
        return wrap(_llm(name, model, tier, clients[model.provider]), fallback=fallback)

    return ResilientLLM(
        primary=build(tier.primary, fallback=False),
        fallback=build(tier.fallback, fallback=True),
        last_resort=build(tier.last_resort, fallback=True) if tier.last_resort else None,
        attempts=config.retry.primary_attempts,
        base_delay=config.retry.backoff_base_s,
    )


def _llm(name, model, tier, client):
    if model.provider in ("openai", "azure_openai"):
        return OpenAILLM(
            name,
            client=client,
            max_tokens=model.max_tokens,
            effort=tier.effort,
            deployment=model.deployment,
        )
    return AnthropicLLM(
        name,
        client=client,
        max_tokens=model.max_tokens,
        effort=tier.effort,
        thinking={"type": model.thinking} if model.thinking else None,
    )


def require_api_key(environ, config):
    """Fails fast when the key of any provider a tier uses is missing or blank, or its endpoint
    (Azure) is missing or not the v1 HTTPS route. Reads the variables named in config; never
    prints a key or an endpoint."""
    used = {
        config.models[model].provider for tier in config.tiers.values() for model in _chain(tier)
    }
    for name, provider in config.providers.items():
        if name in used and not environ.get(provider.api_key_env, "").strip():
            raise MissingAPIKey(
                f"{provider.api_key_env} is not set: add it to .env in the project root"
            )
        if name in used and provider.base_url_env:
            _check_endpoint(environ, provider.base_url_env)


def _check_endpoint(environ, variable):
    endpoint = environ.get(variable, "").strip()
    if not endpoint:
        raise MissingAPIKey(f"{variable} is not set: add it to .env in the project root")
    if not (endpoint.startswith("https://") and endpoint.rstrip("/").endswith("/openai/v1")):
        raise MissingAPIKey(
            f"{variable} must be https://<resource>.openai.azure.com/openai/v1/ (value not shown)"
        )
