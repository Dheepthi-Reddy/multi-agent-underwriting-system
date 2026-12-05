"""Shared by every agent: feedback in the prompt, and checking a model reply against a schema."""

import re

from pydantic import ValidationError

from underwriting.llm import InvalidLLMOutput
from underwriting.prompts import PROMPTS

# A reply wrapped in one ```json fence and nothing else. Prose around the JSON is still rejected.
_JSON_FENCE = re.compile(r"^```(?:json)?\s*\n(?P<body>.*)\n```$", re.DOTALL)


def with_feedback(prompt, feedback):
    """Append the gatekeeper's reasons for rejecting the previous reply, if this is a rerun.
    The wording is config/prompts.toml [feedback]."""
    if not feedback:
        return prompt
    reasons = "\n".join(f"- {reason}" for reason in feedback)
    return f"{prompt}\n\n" + PROMPTS.feedback.template.replace("{reasons}", reasons)


def parse_reply(text, schema):
    """Validate the reply against `schema`, or raise InvalidLLMOutput saying what is wrong."""
    fenced = _JSON_FENCE.match(text.strip())
    body = fenced.group("body") if fenced else text
    try:
        return schema.model_validate_json(body)
    except ValidationError as error:
        raise InvalidLLMOutput(_reasons(error)) from error


def _reasons(error):
    """One line per problem, e.g. 'annual_mileage: Field required; vehicle.colour: Extra ...'."""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'reply'}: {item['msg']}"
        for item in error.errors()
    )
