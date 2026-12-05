"""Tracing: how the system behaved on a case. One span per LLM attempt, one roll-up per agent.

Usage: wrap each model client (primary and fallback separately, beneath ResilientLLM, so every
retry is its own span), and run each agent inside `with tracer.agent(name) as step:`, calling
step.received(...) and step.produced(...) so the roll-up shows what the agent was given and what
it returned, even when code decided without a model call. A step that does not run at all is
recorded with tracer.skip(name, reason=...), so every step of a case appears in its trace.

Everything logged goes through mask_identifiers first, with the case's known identifiers
(name, date of birth, licence number, VIN, address), so a trace shows what each agent
received without exposing who the applicant is. The tracer observes and never decides:
a failed call is recorded and raised again unchanged.
"""

import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

KEEP = 3


def mask_identifiers(text, identifiers):
    """Partly mask every occurrence of each known identifier: first 3 characters, then '*'.

    The longest value goes first, so an identifier inside another (a street inside an
    address) cannot leave part of the longer one showing.
    """
    for value in sorted({value for value in identifiers if value}, key=len, reverse=True):
        text = text.replace(value, _partial(value))
    return text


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
    """One agent's step, rolled up over all its attempts: what it received and produced (masked
    JSON or text), or, for a step that did not run, why."""

    kind: Literal["agent"] = "agent"
    case_id: str
    agent: str
    started_at: datetime
    duration_ms: float
    attempts: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    status: Literal["ok", "error", "skipped"]
    error_type: str | None = None
    input: str | None = None
    output: str | None = None
    reason: str | None = None


class _Step:
    """Handed out by tracer.agent(...): the step records what went in and what came out."""

    def __init__(self):
        self.input = None
        self.output = None
        self.escalated_to_human = False

    def received(self, value):
        self.input = value

    def produced(self, value):
        self.output = value

    def escalated(self, reason):
        self.escalated_to_human = True
        self.output = f"ESCALATED_TO_HUMAN: {reason}"


class Tracer:
    def __init__(self, case_id, *, clock, prices, identifiers, path=None):
        """`prices` maps a model id to its (input, output) price in $ per million tokens.
        `identifiers` are the values to mask, from applications.identifiers(application)."""
        self.case_id = case_id
        self._identifiers = list(identifiers)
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
        step = _Step()
        try:
            yield step
        except BaseException as error:
            escaped = type(error).__name__
            raise
        finally:
            self._agent = None
            self._record(self._roll_up(name, started, self.spans[first:], escaped, step))

    def skip(self, name, *, reason):
        """Record a step that did not run, and why: a knock-out, or an earlier escalation."""
        self._record(
            AgentSpan(
                case_id=self.case_id,
                agent=name,
                started_at=self._clock(),
                duration_ms=0.0,
                attempts=0,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                status="skipped",
                reason=self._mask(reason),
            )
        )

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
            "input": self._mask(prompt),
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
                    error=self._mask(str(error)),
                )
            )
            raise
        self._record(
            AttemptSpan(
                **span,
                model=response.model,
                duration_ms=_ms(started, self._clock()),
                output=self._mask(response.text),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=self._cost(response),
                status="ok",
            )
        )
        return response

    def _mask(self, text):
        return mask_identifiers(text, self._identifiers)

    def _cost(self, response):
        """None for a model with no configured price: unknown is not free."""
        price = self._prices.get(response.model)
        if price is None:
            return None
        per_input, per_output = price
        return (response.input_tokens * per_input + response.output_tokens * per_output) / 1e6

    def _roll_up(self, name, started, attempts, escaped, step):
        last = attempts[-1] if attempts else None
        error_type = escaped or (last.error_type if last and last.status == "error" else None)
        costs = [span.cost_usd for span in attempts]
        failed = error_type is not None or step.escalated_to_human
        return AgentSpan(
            case_id=self.case_id,
            agent=name,
            started_at=started,
            duration_ms=_ms(started, self._clock()),
            attempts=len(attempts),
            input_tokens=sum(span.input_tokens for span in attempts),
            output_tokens=sum(span.output_tokens for span in attempts),
            cost_usd=None if None in costs else sum(costs),
            status="error" if failed else "ok",
            error_type=error_type,
            input=self._as_text(step.input),
            output=self._as_text(step.output),
        )

    def _as_text(self, value):
        """Masked text: a model or a dict as JSON, a string as it is, nothing as None."""
        if value is None:
            return None
        if isinstance(value, BaseModel):
            text = value.model_dump_json()
        elif isinstance(value, str):
            text = value
        else:
            text = json.dumps(value, default=str)
        return self._mask(text)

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
