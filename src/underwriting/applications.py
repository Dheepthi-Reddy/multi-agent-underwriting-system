"""Applications: the structured form and the applicant's free-text statement.

Code checks the form when it is loaded, before any agent runs. A blank field is allowed in
as None (intake marks it missing); a wrong one is refused. The statement is the only part
an LLM reads, so no identifier in the form ever reaches the model.
"""

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt


class _Strict(BaseModel):
    """Rejects any key the form does not declare (e.g. gender)."""

    model_config = ConfigDict(extra="forbid")


class Applicant(_Strict):
    name: str | None
    date_of_birth: date | None
    address: str | None


class License(_Strict):
    number: str | None
    state: str | None
    licensed_since: date | None


class ApplicationVehicle(_Strict):
    year: int | None
    make: str | None
    model: str | None
    vin: str | None
    annual_mileage: NonNegativeInt | None
    primary_use: Literal["commute", "pleasure", "business"] | None


class Disclosures(_Strict):
    accidents_5y: NonNegativeInt | None
    violations_5y: NonNegativeInt | None


class Coverage(_Strict):
    liability: str | None
    collision_deductible: NonNegativeInt | None


class Application(_Strict):
    applicant: Applicant
    license: License
    vehicle: ApplicationVehicle
    disclosures: Disclosures
    coverage: Coverage
    statement: str


def parse_application(data):
    return Application.model_validate(data)


def load_application(path):
    return Application.model_validate_json(Path(path).read_text())


def identifiers(application):
    """The values that identify the applicant, for masking in traces. Blank fields are skipped."""
    values = [
        application.applicant.name,
        application.applicant.date_of_birth,
        application.license.number,
        application.vehicle.vin,
        application.applicant.address,
    ]
    return [str(value) for value in values if value is not None]
