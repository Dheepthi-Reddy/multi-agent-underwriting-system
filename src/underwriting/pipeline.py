"""run_case: one case end to end. Intake, enrichment, risk scoring, recommendation, in order.

A fixed prompt chain. Each step goes through the gatekeeper, inside a tracer agent block, and
its view is built from the ledger when the step starts. A step that escalates stops the case.
Knock-outs need only enrichment's facts, so they are checked before risk scoring: a case that
will be denied anyway is not scored, and pays for no risk call.

The trace shows every step: what each received and produced (also when code decided without a
model call), and for a step that did not run, why (a knock-out, or an earlier escalation).
"""

from dataclasses import dataclass, field

from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.gatekeeper import submit
from underwriting.record import CaseRecord
from underwriting.rules import knockouts
from underwriting.views import enrichment_view, recommendation_view, risk_view


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    status: str  # COMPLETED or ESCALATED_TO_HUMAN
    decision: str | None
    rules: list = field(default_factory=list)
    score: int | None = None
    band: str | None = None
    escalation_reason: str | None = None


def run_case(case_id, application, *, llms, lookups, rulebook, as_of, tracer, ledger):
    """`llms` maps each agent to its client. Returns the outcome; the ledger holds the rest."""

    def record():
        return CaseRecord.from_entries(ledger.entries)

    # Each step builds its input from the ledger when it starts, and shows it to the trace.
    steps = {
        "intake": lambda feedback, trace: intake_agent(
            _shown(trace, application), llm=llms["intake"], feedback=feedback
        ),
        "enrichment": lambda feedback, trace: enrichment_agent(
            _shown(trace, enrichment_view(record(), lookups, as_of=as_of)),
            llm=llms["enrichment"],
            feedback=feedback,
        ),
        "risk_scoring": lambda feedback, trace: risk_scoring_agent(
            _shown(trace, risk_view(record(), as_of=as_of)),
            llm=llms["risk_scoring"],
            rulebook=rulebook,
            feedback=feedback,
        ),
        "recommendation": lambda feedback, trace: recommendation_agent(
            _shown(trace, recommendation_view(record(), as_of=as_of)),
            llm=llms["recommendation"],
            rulebook=rulebook,
            feedback=feedback,
        ),
    }
    names = list(steps)
    for index, (step, run) in enumerate(steps.items()):
        if step == "risk_scoring":
            hits = knockouts(recommendation_view(record(), as_of=as_of))
            if hits:
                fired = ", ".join(hit.id for hit in hits)
                tracer.skip(step, reason=f"knock-out {fired}: denied without a risk score")
                continue
        with tracer.agent(step) as trace:
            accepted = submit(
                ledger, step, lambda *, feedback, run=run, trace=trace: run(feedback, trace)
            )
            if accepted is None:
                trace.escalated(record().escalation_reason)
            else:
                trace.produced(accepted)
        if accepted is None:
            for later in names[index + 1 :]:
                tracer.skip(later, reason=f"case escalated at {step}")
            break
    return _result(case_id, record())


def _shown(trace, value):
    """Record what a step receives, then hand it on unchanged."""
    trace.received(value)
    return value


def _result(case_id, record):
    risk, recommendation = record.risk, record.recommendation
    return CaseResult(
        case_id=case_id,
        status="COMPLETED" if recommendation else record.status,
        decision=recommendation.decision if recommendation else None,
        rules=list(recommendation.rules) if recommendation else [],
        score=risk.score if risk else None,
        band=risk.band if risk else None,
        escalation_reason=record.escalation_reason,
    )
