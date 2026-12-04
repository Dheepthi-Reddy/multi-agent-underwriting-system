"""Tracing: how the system behaved on a case. One span per LLM attempt, one roll-up per agent.

Everything logged goes through mask_identifiers first, so a trace shows what each agent
received without exposing who the applicant is.
"""

import re

# Each pattern finds an identifier by its context and names it `id`; only that part is masked.
# Patterns, not known values: intake's input holds the name and address, which no agent
# extracts, so there is no value to search for. They fit this application format; a new
# format needs new rows in tests/test_masking.py first.
_IDENTIFIERS = [
    # JSON keys in agent replies and views.
    re.compile(r'"(?:license_number|vin|date_of_birth)": "(?P<id>[^"]+)"'),
    # Free text in the application.
    re.compile(r"\b(?:Applicant|Name): (?P<id>[^,.\n]+)"),
    re.compile(r"\bborn (?P<id>\d{4}-\d{2}-\d{2})"),
    re.compile(r"\b[Ll]icen[cs]e(?: number)?:? (?P<id>[A-Z0-9]{5,})\b"),
    re.compile(r"\b(?:garaged at|[Aa]ddress:?) (?P<id>\d+[^,\n]*)"),
    re.compile(r"\b[A-Z][a-z]+ (?P<id>\d{5})\b"),  # ZIP code after a city name
    # A VIN anywhere: 17 characters, no I, O or Q, at least one digit.
    re.compile(r"(?<![A-Za-z0-9])(?P<id>(?=[A-HJ-NPR-Z]*\d)[A-HJ-NPR-Z0-9]{17})(?![A-Za-z0-9])"),
]
KEEP = 3


def mask_identifiers(text):
    """Keep the first 3 characters of each identifier and replace the rest with '*'."""
    for pattern in _IDENTIFIERS:
        text = pattern.sub(_mask_match, text)
    return text


def _mask_match(match):
    start, end = match.span("id")
    offset = match.start()
    whole = match.group(0)
    return whole[: start - offset] + _partial(match["id"]) + whole[end - offset :]


def _partial(value):
    return value[:KEEP] + "*" * max(len(value) - KEEP, 0)
