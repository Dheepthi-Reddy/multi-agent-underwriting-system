"""Model config: which model each agent calls, its fallback, timeout and effort, and every price.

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
from underwriting.llm.resilient import ResilientLLM

AgentName = Literal["intake", "enrichment", "risk_scoring", "recommendation"]
AGENTS = ("intake", "enrichment", "risk_scoring", "recommendation")


class MissingAPIKey(Exception):
    """No Anthropic API key: raised before the first paid call, never after it."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Pricing(_Strict):
    checked_on: date
    source: HttpUrl
    batch_discount: float = Field(gt=0, lt=1)


class Model(_Strict):
    """One model's prices in $ per million tokens, and how it is called."""

    input_per_mtok: PositiveFloat
    output_per_mtok: PositiveFloat
    cache_read_per_mtok: PositiveFloat
    max_tokens: PositiveInt
    # "between_tools" turns thinking off on Sonnet 5.5. None sends no thinking setting at all.
    thinking: Literal["between_tools"] | None = None


class Tier(_Strict):
    primary: str
    fallback: str
    effort: Literal["low", "medium", "high", "xhigh", "max"]
    timeout_s: PositiveFloat


class ModelConfig(_Strict):
    pricing: Pricing
    models: dict[str, Model]
    tiers: dict[str, Tier]
    agents: dict[AgentName, str]

    @model_validator(mode="after")
    def _consistent(self):
        missing = [agent for agent in AGENTS if agent not in self.agents]
        if missing:
            raise ValueError(f"agents without a tier: {', '.join(missing)}")
        for agent, tier in self.agents.items():
            if tier not in self.tiers:
                raise ValueError(f"agent {agent} uses tier {tier!r}, which is not defined")
        for name, tier in self.tiers.items():
            if tier.fallback == tier.primary:
                raise ValueError(f"tier {name}: the fallback must be a different model")
            for model in (tier.primary, tier.fallback):
                if model not in self.models:
                    raise ValueError(f"tier {name} uses {model!r}, which has no price")
        return self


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


def llm_for(agent, config, *, make_client=anthropic_client, wrap=None):
    """The agent's client: its tier's primary, retried, then its fallback. One SDK client.

    `wrap(client, fallback=...)` wraps each model separately, beneath the retries, so a
    tracer (tracer.wrap) records every attempt, not one span for all of them.
    """
    wrap = wrap or (lambda client, *, fallback: client)
    tier = config.tiers[config.agents[agent]]
    client = make_client(timeout=tier.timeout_s)
    return ResilientLLM(
        primary=wrap(_anthropic(tier.primary, tier, config, client), fallback=False),
        fallback=wrap(_anthropic(tier.fallback, tier, config, client), fallback=True),
    )


def _anthropic(name, tier, config, client):
    model = config.models[name]
    return AnthropicLLM(
        name,
        client=client,
        max_tokens=model.max_tokens,
        effort=tier.effort,
        thinking={"type": model.thinking} if model.thinking else None,
    )


def require_api_key(environ):
    """Fails fast when ANTHROPIC_API_KEY is missing or blank. Never prints the key."""
    if not environ.get("ANTHROPIC_API_KEY", "").strip():
        raise MissingAPIKey("ANTHROPIC_API_KEY is not set: add it to .env in the project root")
