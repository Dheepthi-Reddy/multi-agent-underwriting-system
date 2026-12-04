"""Rulebook: the risk factors, when each one applies, its allowed weight range, and the bands.

Read from config/rulebook.toml and checked when loaded. Code decides which factors apply,
from facts it can check; the model only weighs them, within the range allowed here.
All factors, weights and bands are invented for a training lab: not real underwriting guidance.
"""

import itertools
import operator
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

# The facts the risk view holds: the only facts a factor may depend on. No identifiers and no
# personal characteristics, so a factor on gender, for example, cannot even be written.
RISK_FACTS = (
    "driver_age",
    "years_licensed",
    "vehicle_age",
    "vehicle_body_type",
    "annual_mileage",
    "primary_use",
    "at_fault_claims_5y",
    "violations_5y",
    "major_violations_5y",
)
_ORDERING = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}

Weight = Annotated[int, Field(gt=0, le=100)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Condition(_Strict):
    """`fact op value`, e.g. driver_age < 25, or vehicle_body_type in ["sports"]."""

    fact: Literal[RISK_FACTS]
    op: Literal["<", "<=", ">", ">=", "==", "in"]
    value: int | float | str | list[int | str]

    @model_validator(mode="after")
    def _value_fits_op(self):
        if self.op == "in" and not isinstance(self.value, list):
            raise ValueError(f"{self.fact} in: the value must be a list")
        if self.op != "in" and isinstance(self.value, list):
            raise ValueError(f"{self.fact} {self.op}: the value must not be a list")
        if self.op in _ORDERING and isinstance(self.value, str):
            raise ValueError(f"{self.fact} {self.op}: the value must be a number")
        return self


class Factor(_Strict):
    description: str
    when: Condition
    weight: tuple[Weight, Weight]

    @model_validator(mode="after")
    def _range(self):
        low, high = self.weight
        if low > high:
            raise ValueError(f"weight {list(self.weight)}: min is above max")
        return self


class Rules(_Strict):
    """Thresholds for the decision rules (rules.py)."""

    # RF-1: refer a driver licensed for fewer years than this.
    refer_licensed_under_years: PositiveInt


class Rulebook(_Strict):
    # Band name -> highest score in it, rising, ending at 100.
    bands: dict[str, int] = Field(min_length=1)
    rules: Rules
    factors: dict[str, Factor] = Field(min_length=1)

    @model_validator(mode="after")
    def _bands_cover_0_to_100(self):
        tops = list(self.bands.values())
        rising = all(a < b for a, b in itertools.pairwise(tops))
        if tops[0] < 0 or tops[-1] != 100 or not rising:
            raise ValueError(f"bands {self.bands}: tops must rise from 0 or more and end at 100")
        return self


def parse_rulebook(data):
    return Rulebook.model_validate(data)


def load_rulebook(path):
    return parse_rulebook(tomllib.loads(Path(path).read_text()))


def band_for(rulebook, score):
    """The first band whose top is at or above the score."""
    if not 0 <= score <= 100:
        raise ValueError(f"score {score} is outside 0-100")
    return next(band for band, top in rulebook.bands.items() if score <= top)


def triggered(rulebook, facts):
    """The factors that apply to `facts` ({fact id: value}), in rulebook order.

    A missing or unknown value never triggers a factor: it refers the case instead (RF-4).
    """
    return [
        name for name, factor in rulebook.factors.items() if _applies(factor.when, facts)
    ]


def _applies(condition, facts):
    value = facts.get(condition.fact)
    if value is None:
        return False
    if condition.op == "in":
        return value in condition.value
    if condition.op == "==":
        return value == condition.value
    return _ORDERING[condition.op](value, condition.value)
