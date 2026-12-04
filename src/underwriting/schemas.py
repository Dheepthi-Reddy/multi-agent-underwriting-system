"""The shapes agents propose. Pydantic checks every model reply against these in code."""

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
