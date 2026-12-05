"""Prompts: every system prompt and the rerun feedback text live in config/prompts.toml.

The prompt text can then be reviewed and changed in one file, without touching code. It is
checked when loaded, so a missing prompt or a template without its placeholder stops the
run before any call is paid for. Code still builds each case's data, and the tags the
prompts refer to (<statement>, <case>, <factors>, <rules>).
"""

import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.builders import a_rulebook
from underwriting.agents import enrichment, intake, recommendation, risk_scoring
from underwriting.agents.replies import with_feedback
from underwriting.prompts import PROMPTS, load_prompts, parse_prompts
from underwriting.rulebook import parse_rulebook

ROOT = Path(__file__).resolve().parents[1]
REPO_PROMPTS = ROOT / "config" / "prompts.toml"
AGENT_MODULES = ROOT / "src" / "underwriting" / "agents"


def _prompts_with(section, key, value):
    data = tomllib.loads(REPO_PROMPTS.read_text())
    data[section][key] = value
    return data


def _prompts_without(section):
    data = tomllib.loads(REPO_PROMPTS.read_text())
    del data[section]
    return data


INVALID_PROMPTS = [
    {"id": "no-intake", "data": _prompts_without("intake")},
    {"id": "no-feedback", "data": _prompts_without("feedback")},
    {"id": "empty-prompt", "data": _prompts_with("enrichment", "system", "  ")},
    {"id": "unknown-field", "data": _prompts_with("intake", "temperature", 0)},
    {
        # The rulebook's factors go where {catalogue} is; without it the model never sees them.
        "id": "risk-without-catalogue",
        "data": _prompts_with("risk_scoring", "system", "Weigh the factors."),
    },
    {
        "id": "feedback-without-reasons",
        "data": _prompts_with("feedback", "template", "Your previous reply was rejected."),
    },
]


# ---------- parse_prompts ----------


@pytest.mark.parametrize("case", INVALID_PROMPTS, ids=lambda c: c["id"])
def test_parse_prompts_rejects_invalid_prompts(case):
    with pytest.raises(ValidationError):
        parse_prompts(case["data"])


def test_parse_prompts_unknown_section_is_rejected():
    data = tomllib.loads(REPO_PROMPTS.read_text())
    data["underwriter"] = {"system": "You underwrite."}

    with pytest.raises(ValidationError, match="underwriter"):
        parse_prompts(data)


# ---------- config/prompts.toml ----------


def test_prompts_are_loaded_from_the_repo_file():
    assert PROMPTS == load_prompts(REPO_PROMPTS)


@pytest.mark.parametrize(
    ("module", "section"),
    [(intake, "intake"), (enrichment, "enrichment"), (recommendation, "recommendation")],
    ids=["intake", "enrichment", "recommendation"],
)
def test_agent_system_prompt_comes_from_config(module, section):
    assert module.SYSTEM_PROMPT == getattr(PROMPTS, section).system


def test_risk_scoring_system_prompt_fills_the_catalogue_into_the_config_text():
    before, after = PROMPTS.risk_scoring.system.split("{catalogue}")

    system = risk_scoring.system_prompt(parse_rulebook(a_rulebook()))

    assert (system.startswith(before), system.endswith(after)) == (True, True)


def test_risk_scoring_system_prompt_leaves_no_placeholder():
    system = risk_scoring.system_prompt(parse_rulebook(a_rulebook()))

    assert "{catalogue}" not in system


def test_with_feedback_uses_the_configured_template():
    expected = "the case\n\n" + PROMPTS.feedback.template.replace("{reasons}", "- too high")

    assert with_feedback("the case", ["too high"]) == expected


def test_with_feedback_without_feedback_leaves_the_prompt_unchanged():
    assert with_feedback("the case", []) == "the case"


def test_no_agent_module_holds_prompt_text():
    # Every system prompt ends with this instruction; finding it in code means a second copy.
    holders = [
        path.name
        for path in AGENT_MODULES.glob("*.py")
        if "Reply with one JSON object" in path.read_text()
    ]

    assert holders == []
