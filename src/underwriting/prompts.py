"""Prompts: every system prompt and the rerun feedback text, from config/prompts.toml.

Checked when loaded, so a missing prompt or a template without its placeholder stops the run
before any paid call. Loaded once, on import: the agents read PROMPTS.
"""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

PROMPTS_PATH = Path(__file__).resolve().parents[2] / "config" / "prompts.toml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AgentPrompt(_Strict):
    system: str

    @field_validator("system")
    @classmethod
    def _not_blank(cls, text):
        if not text.strip():
            raise ValueError("the system prompt is empty")
        return text


class RiskScoringPrompt(AgentPrompt):
    @field_validator("system")
    @classmethod
    def _has_catalogue(cls, text):
        if "{catalogue}" not in text:
            raise ValueError("needs {catalogue}, where the rulebook's factors go")
        return text


class FeedbackPrompt(_Strict):
    template: str

    @field_validator("template")
    @classmethod
    def _has_reasons(cls, text):
        if "{reasons}" not in text:
            raise ValueError("needs {reasons}, where the rejection reasons go")
        return text


class Prompts(_Strict):
    intake: AgentPrompt
    enrichment: AgentPrompt
    risk_scoring: RiskScoringPrompt
    recommendation: AgentPrompt
    feedback: FeedbackPrompt


def parse_prompts(data):
    return Prompts.model_validate(data)


def load_prompts(path):
    return parse_prompts(tomllib.loads(Path(path).read_text()))


PROMPTS = load_prompts(PROMPTS_PATH)
