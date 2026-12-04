"""The shapes agents propose. Pydantic checks every model reply against these in code."""

from datetime import date
from typing import Literal

from pydantic import BaseModel


class Vehicle(BaseModel):
    year: int | None
    make: str | None
    model: str | None
    vin: str | None


class IntakeFacts(BaseModel):
    """What the intake model must return. A fact it cannot find is null, never invented."""

    date_of_birth: date | None
    license_number: str | None
    licensed_since: date | None
    vehicle: Vehicle
    annual_mileage: int | None
    primary_use: Literal["commute", "pleasure", "business"] | None
    disclosed_accidents_5y: int | None
    disclosed_violations_5y: int | None
    missing_fields: list[str]
    injection_suspected: bool


class IntakeProposal(IntakeFacts):
    """The facts plus what the call cost, for tracing and the cost report."""

    input_tokens: int
    output_tokens: int
    model: str
