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


class VehicleRecord(_Strict):
    """What the VIN lookup knows about a vehicle."""

    year: int
    make: str
    model: str
    body_type: Literal["sedan", "hatchback", "wagon", "suv", "minivan", "truck", "coupe", "sports"]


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
    """Counts computed by code, conflicts checked by code, and what the call cost."""

    at_fault_claims_5y: int | None
    violations_5y: int | None
    major_violations_5y: int | None
    conflicts: list[Conflict]
    input_tokens: int
    output_tokens: int
    model: str
