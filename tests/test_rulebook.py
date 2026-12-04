"""Rulebook: the risk factors, when each one applies, its allowed weight range, and the bands.

Code decides which factors apply, from facts it can check (driver_age < 25). The model only
weighs them, within the range the rulebook allows. A factor on a fact the risk view does not
hold, such as gender, is rejected when the rulebook loads.
All factors, weights and bands are invented for a training lab: not real underwriting guidance.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.builders import a_rulebook, a_rulebook_with, a_rulebook_without
from underwriting.rulebook import band_for, load_rulebook, parse_rulebook, triggered

REPO_RULEBOOK = Path(__file__).resolve().parents[1] / "config" / "rulebook.toml"

INVALID_RULEBOOKS = [
    {"id": "no-bands", "rulebook": a_rulebook_without("bands")},
    {"id": "no-factors", "rulebook": a_rulebook_with("factors", {})},
    {"id": "bands-not-rising", "rulebook": a_rulebook_with("bands.medium", 30)},
    # Two bands with the same top: the second could never be reached.
    {"id": "bands-level", "rulebook": a_rulebook_with("bands.medium", 39)},
    {"id": "bands-not-ending-at-100", "rulebook": a_rulebook_with("bands.high", 90)},
    {"id": "band-below-0", "rulebook": a_rulebook_with("bands.low", -1)},
    {
        # Fairness: a protected characteristic is not a fact the risk view holds.
        "id": "factor-on-gender",
        "rulebook": a_rulebook_with("factors.young_driver.when.fact", "gender"),
    },
    {"id": "unknown-op", "rulebook": a_rulebook_with("factors.young_driver.when.op", "~")},
    {
        "id": "less-than-a-word",
        "rulebook": a_rulebook_with("factors.young_driver.when.value", "young"),
    },
    {
        "id": "less-than-a-list",
        "rulebook": a_rulebook_with("factors.young_driver.when.value", [25]),
    },
    {"id": "in-without-a-list", "rulebook": a_rulebook_with("factors.sports_car.when.value", "x")},
    {
        "id": "weight-min-above-max",
        "rulebook": a_rulebook_with("factors.sports_car.weight", [20, 10]),
    },
    {"id": "weight-zero", "rulebook": a_rulebook_with("factors.sports_car.weight", [0, 10])},
    {"id": "weight-over-100", "rulebook": a_rulebook_with("factors.sports_car.weight", [10, 101])},
    {"id": "weight-not-a-pair", "rulebook": a_rulebook_with("factors.sports_car.weight", [10])},
    {"id": "no-description", "rulebook": a_rulebook_without("factors.sports_car.description")},
    {"id": "unknown-factor-key", "rulebook": a_rulebook_with("factors.sports_car.cap", 5)},
    {"id": "no-rules", "rulebook": a_rulebook_without("rules")},
    {
        "id": "zero-licensed-years",
        "rulebook": a_rulebook_with("rules.refer_licensed_under_years", 0),
    },
]

# (score, band) at every boundary of the real bands: low 0-39, medium 40-69, high 70-100.
BANDS = [(0, "low"), (39, "low"), (40, "medium"), (69, "medium"), (70, "high"), (100, "high")]

# One row per comparison: whether `young_driver` (driver_age <op> value) applies.
CONDITIONS = [
    {"id": "less-than-below", "op": "<", "value": 25, "age": 24, "applies": True},
    {"id": "less-than-equal", "op": "<", "value": 25, "age": 25, "applies": False},
    {"id": "at-most-equal", "op": "<=", "value": 25, "age": 25, "applies": True},
    {"id": "more-than-equal", "op": ">", "value": 25, "age": 25, "applies": False},
    {"id": "more-than-above", "op": ">", "value": 25, "age": 26, "applies": True},
    {"id": "at-least-equal", "op": ">=", "value": 25, "age": 25, "applies": True},
    {"id": "at-least-below", "op": ">=", "value": 25, "age": 24, "applies": False},
    {"id": "equal", "op": "==", "value": 25, "age": 25, "applies": True},
    {"id": "not-equal", "op": "==", "value": 25, "age": 26, "applies": False},
]

# The facts risk scoring sees for each mock case, as of 2026-12-01.
CASE_FACTS = {
    "CASE-A": {
        "driver_age": 40,
        "years_licensed": 22,
        "vehicle_age": 5,
        "vehicle_body_type": "sedan",
        "annual_mileage": 11000,
        "primary_use": "commute",
        "at_fault_claims_5y": 0,
        "violations_5y": 0,
        "major_violations_5y": 0,
    },
    "CASE-B": {
        "driver_age": 22,
        "years_licensed": 5,
        "vehicle_age": 3,
        "vehicle_body_type": "sports",
        "annual_mileage": 15000,
        "primary_use": "pleasure",
        "at_fault_claims_5y": 2,
        "violations_5y": 2,
        "major_violations_5y": 1,
    },
    "CASE-C": {
        "driver_age": 35,
        "years_licensed": 18,
        "vehicle_age": 7,
        "vehicle_body_type": "wagon",
        "annual_mileage": 9000,
        "primary_use": "business",
        "at_fault_claims_5y": 1,
        "violations_5y": 0,
        "major_violations_5y": 0,
    },
}

CASE_FACTORS = [
    {"case": "CASE-A", "factors": []},
    {
        "case": "CASE-B",
        "factors": [
            "young_driver",
            "at_fault_claims",
            "violations",
            "major_violation",
            "high_performance_vehicle",
        ],
    },
    {"case": "CASE-C", "factors": ["at_fault_claims", "business_use"]},
]


def _young_driver_rule(op, value):
    condition = {"fact": "driver_age", "op": op, "value": value}
    return parse_rulebook(a_rulebook_with("factors.young_driver.when", condition))


def _repo_weights(case_id, end):
    """The lowest (end=0) or highest (end=1) score the case's factors allow."""
    rulebook = load_rulebook(REPO_RULEBOOK)
    return sum(
        rulebook.factors[factor].weight[end] for factor in triggered(rulebook, CASE_FACTS[case_id])
    )


# ---------- parse_rulebook ----------


def test_parse_rulebook_reads_the_weight_range():
    assert parse_rulebook(a_rulebook()).factors["young_driver"].weight == (15, 25)


@pytest.mark.parametrize("case", INVALID_RULEBOOKS, ids=lambda c: c["id"])
def test_parse_rulebook_rejects_invalid_rulebook(case):
    with pytest.raises(ValidationError):
        parse_rulebook(case["rulebook"])


def test_parse_rulebook_error_names_the_unknown_fact():
    rulebook = a_rulebook_with("factors.young_driver.when.fact", "gender")

    with pytest.raises(ValidationError, match="gender"):
        parse_rulebook(rulebook)


# ---------- band_for ----------


@pytest.mark.parametrize(("score", "band"), BANDS)
def test_band_for_boundaries(score, band):
    assert band_for(parse_rulebook(a_rulebook()), score) == band


@pytest.mark.parametrize("score", [-1, 101])
def test_band_for_score_out_of_range_raises_value_error(score):
    with pytest.raises(ValueError, match=str(score)):
        band_for(parse_rulebook(a_rulebook()), score)


# ---------- triggered: which factors apply ----------


@pytest.mark.parametrize("case", CONDITIONS, ids=lambda c: c["id"])
def test_triggered_compares_the_fact(case):
    rulebook = _young_driver_rule(case["op"], case["value"])

    applies = "young_driver" in triggered(rulebook, {"driver_age": case["age"]})

    assert applies is case["applies"]


def test_triggered_in_matches_a_listed_value():
    facts = {"vehicle_body_type": "sports"}

    assert triggered(parse_rulebook(a_rulebook()), facts) == ["sports_car"]


def test_triggered_in_ignores_an_unlisted_value():
    assert triggered(parse_rulebook(a_rulebook()), {"vehicle_body_type": "sedan"}) == []


def test_triggered_missing_fact_never_applies():
    # A missing value refers the case (RF-4); it is never scored as if it were known.
    assert triggered(parse_rulebook(a_rulebook()), {"driver_age": None}) == []


def test_triggered_absent_fact_never_applies():
    assert triggered(parse_rulebook(a_rulebook()), {}) == []


def test_triggered_lists_factors_in_rulebook_order():
    facts = {"vehicle_body_type": "sports", "driver_age": 22}

    assert triggered(parse_rulebook(a_rulebook()), facts) == ["young_driver", "sports_car"]


# ---------- config/rulebook.toml ----------


def test_repo_rulebook_bands():
    assert load_rulebook(REPO_RULEBOOK).bands == {"low": 39, "medium": 69, "high": 100}


def test_repo_rulebook_refers_drivers_licensed_under_1_year():
    assert load_rulebook(REPO_RULEBOOK).rules.refer_licensed_under_years == 1


@pytest.mark.parametrize("case", CASE_FACTORS, ids=lambda c: c["case"])
def test_repo_rulebook_factors_for_mock_case(case):
    rulebook = load_rulebook(REPO_RULEBOOK)

    assert triggered(rulebook, CASE_FACTS[case["case"]]) == case["factors"]


def test_repo_rulebook_case_b_is_high_even_at_lowest_weights():
    # B must not land in medium whatever weights the model picks within the ranges.
    assert _repo_weights("CASE-B", end=0) >= 70


def test_repo_rulebook_case_c_cannot_reach_high():
    # C is referred for its undisclosed claim (RF-2), not scored as a high risk.
    assert _repo_weights("CASE-C", end=1) < 70
