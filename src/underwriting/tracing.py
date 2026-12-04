"""Tracing: how the system behaved on a case. One span per LLM attempt, one roll-up per agent.

Usage: wrap each model client (primary and fallback separately, beneath ResilientLLM, so every
retry is its own span), and run each agent inside `with tracer.agent(name):`.

Everything logged goes through mask_identifiers first, so a trace shows what each agent
received without exposing who the applicant is. The tracer observes and never decides:
a failed call is recorded and raised again unchanged.
"""

import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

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


# ---------- spans ----------


class _Span(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AttemptSpan(_Span):
    """One call to one model: what it received, what it returned, how long, how much."""

    kind: Literal["attempt"] = "attempt"
    case_id: str
    agent: str
    attempt: int
    model: str | None
    fallback_used: bool
    started_at: datetime
    duration_ms: float
    input: str
    output: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    status: Literal["ok", "error"]
    error_type: str | None = None
    error: str | None = None


class AgentSpan(_Span):
    """One agent's step, rolled up over all its attempts."""

    kind: Literal["agent"] = "agent"
    case_id: str
    agent: str
    started_at: datetime
    duration_ms: float
    attempts: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    status: Literal["ok", "error"]
    error_type: str | None = None


class Tracer:
    def __init__(self, case_id, *, clock, prices, path=None):
        """`prices` maps a model id to its (input, output) price in $ per million tokens."""
        self.case_id = case_id
        self.spans = []
        self.agent_spans = []
        self._clock = clock
        self._prices = dict(prices)
        self._path = Path(path) if path else None
        self._agent = None
        self._attempt = 0

    def wrap(self, client, *, fallback=False):
        """A client of the same shape that records one span per call."""
        return _TracedLLM(self, client, fallback)

    @contextmanager
    def agent(self, name):
        """Name the agent for the calls inside the block; write its roll-up when it ends."""
        started = self._clock()
        self._agent, self._attempt = name, 0
        first = len(self.spans)
        escaped = None
        try:
            yield
        except BaseException as error:
            escaped = type(error).__name__
            raise
        finally:
            self._agent = None
            self._record(self._roll_up(name, started, self.spans[first:], escaped))

    def _call(self, client, fallback, system, prompt):
        if self._agent is None:
            raise RuntimeError("LLM call outside tracer.agent(...): every span needs an agent")
        self._attempt += 1
        started = self._clock()
        span = {
            "case_id": self.case_id,
            "agent": self._agent,
            "attempt": self._attempt,
            "fallback_used": fallback,
            "started_at": started,
            "input": mask_identifiers(prompt),
        }
        try:
            response = client(system, prompt)
        except Exception as error:
            self._record(
                AttemptSpan(
                    **span,
                    model=getattr(client, "model", None),
                    duration_ms=_ms(started, self._clock()),
                    output=None,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    status="error",
                    error_type=type(error).__name__,
                    error=mask_identifiers(str(error)),
                )
            )
            raise
        self._record(
            AttemptSpan(
                **span,
                model=response.model,
                duration_ms=_ms(started, self._clock()),
                output=mask_identifiers(response.text),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=self._cost(response),
                status="ok",
            )
        )
        return response

    def _cost(self, response):
        """None for a model with no configured price: unknown is not free."""
        price = self._prices.get(response.model)
        if price is None:
            return None
        per_input, per_output = price
        return (response.input_tokens * per_input + response.output_tokens * per_output) / 1e6

    def _roll_up(self, name, started, attempts, escaped):
        last = attempts[-1] if attempts else None
        error_type = escaped or (last.error_type if last and last.status == "error" else None)
        costs = [span.cost_usd for span in attempts]
        return AgentSpan(
            case_id=self.case_id,
            agent=name,
            started_at=started,
            duration_ms=_ms(started, self._clock()),
            attempts=len(attempts),
            input_tokens=sum(span.input_tokens for span in attempts),
            output_tokens=sum(span.output_tokens for span in attempts),
            cost_usd=None if None in costs else sum(costs),
            status="error" if error_type else "ok",
            error_type=error_type,
        )

    def _record(self, span):
        (self.spans if span.kind == "attempt" else self.agent_spans).append(span)
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a") as file:
                file.write(span.model_dump_json() + "\n")


class _TracedLLM:
    """Same llm(system, prompt) shape as the client it wraps, and the same .model if it has one."""

    def __init__(self, tracer, client, fallback):
        self._tracer = tracer
        self._client = client
        self._fallback = fallback
        if hasattr(client, "model"):
            self.model = client.model

    def __call__(self, system, prompt):
        return self._tracer._call(self._client, self._fallback, system, prompt)


def _ms(started, ended):
    return (ended - started).total_seconds() * 1000
