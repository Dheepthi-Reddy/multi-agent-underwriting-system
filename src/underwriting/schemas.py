"""Shapes checked in code: what agents propose, and the lookup records code reads.

Pydantic checks every model reply and every lookup file against these.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt


class _Strict(BaseModel):
    """Rejects any key the schema does not declare, so a model cannot add fields (e.g. gender)."""

    model_config = ConfigDict(extra="forbid")


class Vehicle(_Strict):
    year: int | None
    make: str | None
    model: str | None
    vin: str | None


class IntakeFacts(_Strict):
    """The facts code reads from the application form. A blank field is None, never invented."""

    date_of_birth: date | None
    license_number: str | None
    licensed_since: date | None
    vehicle: Vehicle
    annual_mileage: NonNegativeInt | None
    primary_use: Literal["commute", "pleasure", "business"] | None
    disclosed_accidents_5y: NonNegativeInt | None
    disclosed_violations_5y: NonNegativeInt | None
    missing_fields: list[str]
    injection_suspected: bool


class Mention(_Strict):
    """Something the statement brings up, in the statement's own words."""

    topic: Literal["accident", "violation", "claim", "other"]
    quote: str = Field(min_length=1)


class StatementReply(_Strict):
    """What the intake model must return after reading the statement."""

    mentions: list[Mention]
    injection_suspected: bool


class IntakeProposal(IntakeFacts):
    """The form's facts, what the statement mentions, and what the call cost."""

    statement_mentions: list[Mention]
    input_tokens: int
    output_tokens: int
    model: str


# ---------- lookup records (data/lookups/*.json) ----------


class Violation(_Strict):
    type: Literal["speeding", "dui", "reckless", "distracted", "other"]
    date: date


class MVRRecord(_Strict):
    """A motor vehicle record: the state's driving record for one licence."""

    license_status: Literal["valid", "suspended", "revoked"]
    violations: list[Violation]


class Claim(_Strict):
    date: date
    at_fault: bool
    amount_usd: NonNegativeInt


BodyType = Literal["sedan", "hatchback", "wagon", "suv", "minivan", "truck", "coupe", "sports"]
Status = Literal["verified", "self_reported", "conflicting", "missing"]


class VehicleRecord(_Strict):
    """What the VIN lookup knows about a vehicle."""

    year: int
    make: str
    model: str
    body_type: BodyType


# ---------- enrichment ----------


class EnrichmentView(_Strict):
    """What enrichment sees: disclosures and lookup results. No name, licence number or VIN."""

    as_of: date
    disclosed_accidents_5y: NonNegativeInt | None
    disclosed_violations_5y: NonNegativeInt | None
    stated_vehicle_year: int | None
    mvr: MVRRecord | None
    claims: list[Claim] | None
    vehicle_record: VehicleRecord | None


class Conflict(_Strict):
    """A disclosed value the records contradict."""

    field: Literal["disclosed_accidents_5y", "disclosed_violations_5y", "vehicle_year"]
    disclosed: int
    on_record: int
    explanation: str


class EnrichmentReply(_Strict):
    """What the enrichment model must return."""

    conflicts: list[Conflict]


class EnrichmentProposal(_Strict):
    """Counts and body type taken from the records by code, conflicts checked by code, and
    what the call cost."""

    at_fault_claims_5y: int | None
    violations_5y: int | None
    major_violations_5y: int | None
    vehicle_body_type: BodyType | None
    license_status: Literal["valid", "suspended", "revoked"] | None
    conflicts: list[Conflict]
    input_tokens: int
    output_tokens: int
    model: str


# ---------- risk scoring ----------


class RiskFact(_Strict):
    value: int | str | None
    status: Status


class RiskView(_Strict):
    """What risk scoring sees: the rulebook's facts with their statuses. No identifiers, no
    dates of birth or licensing (they arrive as ages), no free text."""

    as_of: date
    facts: dict[str, RiskFact]

    def values(self):
        """{fact id: value}, as rulebook.triggered() reads them."""
        return {fact_id: fact.value for fact_id, fact in self.facts.items()}


class ScoredFactor(_Strict):
    """One factor that applies, weighed within its range, with the facts behind the weight."""

    factor: str
    weight: int
    cites: list[str] = Field(min_length=1)
    reason: str


class RiskReply(_Strict):
    """What the risk scoring model must return. No score and no band: code computes those."""

    factors: list[ScoredFactor]


class RiskAssessment(_Strict):
    """The checked factors, and the score and band code computed from them."""

    factors: list[ScoredFactor]
    score: int = Field(ge=0, le=100)
    band: str


class RiskProposal(RiskAssessment):
    """The assessment and what the call cost. No call (nothing applied) means no model."""

    input_tokens: int
    output_tokens: int
    model: str | None


# ---------- recommendation ----------

Decision = Literal["approve", "deny", "refer"]


class RecommendationView(_Strict):
    """What recommendation sees: the risk facts plus licence status, the risk result, the
    conflicts and the injection flag. No identifiers, no dates, no free text from the form."""

    facts: dict[str, RiskFact]
    # None when a knock-out fired after enrichment and risk scoring was skipped.
    score: int | None
    band: str | None
    factors: list[ScoredFactor]
    conflicts: list[Conflict]
    injection_suspected: bool


class RecommendationReply(_Strict):
    """What the recommendation model must return. Rules are code's to apply, not the model's."""

    decision: Decision
    rationale: str
    cites: list[str] = Field(min_length=1)


class Recommendation(_Strict):
    """The final decision, what the model proposed (None if code decided alone), the rules
    that fired, and the rationale with its cites."""

    decision: Decision
    model_decision: Decision | None
    rules: list[str]
    rationale: str
    cites: list[str]


class RecommendationProposal(Recommendation):
    input_tokens: int
    output_tokens: int
    model: str | None
