"""Shapes checked in code: what agents propose, and the lookup records code reads.

Pydantic checks every model reply and every lookup file against these.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt


class _Strict(BaseModel):
    """Rejects any key the schema does not declare, so a model cannot add fields (e.g. gender)."""

    model_config = ConfigDict(extra="forbid")


class Vehicle(_Strict):
    year: int | None
    make: str | None
    model: str | None
    vin: str | None


class IntakeFacts(_Strict):
    """What the intake model must return. A fact it cannot find is null, never invented."""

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


class IntakeProposal(IntakeFacts):
    """The facts plus what the call cost, for tracing and the cost report."""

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
