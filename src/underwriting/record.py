"""The case record: the current state of one case, rebuilt from its ledger and never stored.

Only accepted entries change it; rejected ones are history, never facts. Every fact carries a
source (application or records) and a status (verified, self_reported, conflicting, missing).
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from underwriting.schemas import (
    Conflict,
    EnrichmentProposal,
    IntakeProposal,
    Recommendation,
    RecommendationProposal,
    RiskAssessment,
    RiskProposal,
)

# Proposal keys that describe the call or the reply, not the applicant.
_NOT_FACTS = {
    "missing_fields",
    "injection_suspected",
    "statement_mentions",
    "input_tokens",
    "output_tokens",
    "model",
}
# The facts enrichment takes from the records: verified, or missing when no record was found.
RECORD_FACTS = (
    "at_fault_claims_5y",
    "violations_5y",
    "major_violations_5y",
    "vehicle_body_type",
    "license_status",
)
# The fact each conflict contradicts.
CONFLICT_FACT = {
    "disclosed_accidents_5y": "disclosed_accidents_5y",
    "disclosed_violations_5y": "disclosed_violations_5y",
    "vehicle_year": "vehicle.year",
}


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    value: Any
    source: Literal["application", "records"]
    status: Literal["verified", "self_reported", "conflicting", "missing"]


class CaseRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["IN_PROGRESS", "ESCALATED_TO_HUMAN"] = "IN_PROGRESS"
    escalation_reason: str | None = None
    facts: dict[str, Fact] = Field(default_factory=dict)
    conflicts: list[Conflict] = Field(default_factory=list)
    injection_suspected: bool = False
    risk: RiskAssessment | None = None
    recommendation: Recommendation | None = None

    @classmethod
    def from_entries(cls, entries):
        """Replay the ledger in order. The same entries always give the same record."""
        record = cls()
        for entry in entries:
            if entry.kind == "escalated":
                record.status = "ESCALATED_TO_HUMAN"
                record.escalation_reason = entry.data["reason"]
            elif entry.kind == "accepted":
                _APPLY[entry.step](record, entry.data)
        return record


def _apply_intake(record, data):
    proposal = IntakeProposal.model_validate(data)
    for fact_id, value in _flatten(proposal.model_dump(exclude=_NOT_FACTS)):
        status = "missing" if value is None else "self_reported"
        record.facts[fact_id] = Fact(id=fact_id, value=value, source="application", status=status)
    record.injection_suspected = proposal.injection_suspected


def _apply_enrichment(record, data):
    proposal = EnrichmentProposal.model_validate(data)
    for name in RECORD_FACTS:
        value = getattr(proposal, name)
        status = "missing" if value is None else "verified"
        record.facts[name] = Fact(id=name, value=value, source="records", status=status)
    record.conflicts = list(proposal.conflicts)
    for conflict in proposal.conflicts:
        fact_id = CONFLICT_FACT[conflict.field]
        record.facts[fact_id] = record.facts[fact_id].model_copy(update={"status": "conflicting"})


def _apply_risk(record, data):
    proposal = RiskProposal.model_validate(data)
    record.risk = RiskAssessment(factors=proposal.factors, score=proposal.score, band=proposal.band)


def _apply_recommendation(record, data):
    proposal = RecommendationProposal.model_validate(data)
    record.recommendation = Recommendation.model_validate(
        proposal.model_dump(include=set(Recommendation.model_fields))
    )


def _flatten(values, prefix=""):
    """Yield (id, value) pairs, nested keys as 'vehicle.year'."""
    for key, value in values.items():
        if isinstance(value, dict):
            yield from _flatten(value, prefix=f"{prefix}{key}.")
        else:
            yield prefix + key, value


_APPLY = {
    "intake": _apply_intake,
    "enrichment": _apply_enrichment,
    "risk_scoring": _apply_risk,
    "recommendation": _apply_recommendation,
}
