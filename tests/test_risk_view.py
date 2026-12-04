"""risk_view: what risk scoring sees. Facts with their statuses, ages computed by code.

The view holds exactly the facts the rulebook may use (RISK_FACTS). Dates of birth and
licensing become ages, so neither date, nor any identifier, reaches the model.
"""

from datetime import UTC, date, datetime

import pytest

from tests.builders import a_conflict, a_vehicle, an_enrichment_proposal, an_intake_proposal
from underwriting.ledger import Ledger
from underwriting.record import CaseRecord
from underwriting.rulebook import RISK_FACTS
from underwriting.views import risk_view

AS_OF = date(2026, 12, 1)
# The builders' applicant: born 1986-05-14, licensed 2004-06-01, a 2021 car.
IDENTIFIERS = ["Sam Lee", "D1234567", "4T1B11HK5MU000001", "12 Elm Street"]
DATES = ["1986-05-14", "2004-06-01"]

# Whole years between date_of_birth and as_of: the birthday must have been reached.
AGES = [
    {"id": "birthday-today", "born": "1986-12-01", "as_of": date(2026, 12, 1), "age": 40},
    {"id": "birthday-tomorrow", "born": "1986-12-02", "as_of": date(2026, 12, 1), "age": 39},
    {"id": "birthday-yesterday", "born": "1986-11-30", "as_of": date(2026, 12, 1), "age": 40},
    # Born on 29 February: a year older on 1 March in a year without one.
    {"id": "leap-day-not-yet", "born": "2004-02-29", "as_of": date(2026, 2, 28), "age": 21},
    {"id": "leap-day-reached", "born": "2004-02-29", "as_of": date(2026, 3, 1), "age": 22},
]

# (fact, status) for the builders' clean case: intake, then enrichment, no conflicts.
STATUSES = [
    ("driver_age", "self_reported"),
    ("years_licensed", "self_reported"),
    ("vehicle_age", "self_reported"),
    ("annual_mileage", "self_reported"),
    ("primary_use", "self_reported"),
    ("vehicle_body_type", "verified"),
    ("at_fault_claims_5y", "verified"),
    ("violations_5y", "verified"),
    ("major_violations_5y", "verified"),
]


def _record(intake=None, enrichment=None):
    ledger = Ledger("CASE-T", clock=lambda: datetime(2026, 12, 1, tzinfo=UTC))
    ledger.append(step="intake", kind="accepted", data=an_intake_proposal(**(intake or {})))
    proposal = an_enrichment_proposal(**(enrichment or {}))
    ledger.append(step="enrichment", kind="accepted", data=proposal)
    return CaseRecord.from_entries(ledger.entries)


def _view(intake=None, enrichment=None, as_of=AS_OF):
    return risk_view(_record(intake, enrichment), as_of=as_of)


# ---------- declared fields only ----------


def test_risk_view_has_exactly_the_rulebook_facts():
    # A fact the rulebook cannot use has no reason to reach the model.
    assert set(_view().facts) == set(RISK_FACTS)


@pytest.mark.parametrize("secret", IDENTIFIERS + DATES)
def test_risk_view_contains_no_identifier_or_date(secret):
    assert secret not in _view().model_dump_json()


def test_risk_view_carries_as_of():
    assert _view().as_of == AS_OF


# ---------- computed by code ----------


@pytest.mark.parametrize("case", AGES, ids=lambda c: c["id"])
def test_risk_view_driver_age(case):
    view = _view(intake={"date_of_birth": case["born"]}, as_of=case["as_of"])

    assert view.facts["driver_age"].value == case["age"]


def test_risk_view_years_licensed():
    # Licensed on 2004-06-01: 22 full years by 2026-12-01.
    assert _view().facts["years_licensed"].value == 22


def test_risk_view_vehicle_age():
    assert _view().facts["vehicle_age"].value == 5


def test_risk_view_next_years_model_is_age_zero():
    # Model years run ahead of the calendar: a 2027 car bought in 2026 is new, not -1.
    view = _view(intake={"vehicle": a_vehicle(year=2027)})

    assert view.facts["vehicle_age"].value == 0


def test_risk_view_copies_annual_mileage():
    assert _view(intake={"annual_mileage": 18500}).facts["annual_mileage"].value == 18500


def test_risk_view_copies_the_record_counts():
    view = _view(enrichment={"major_violations_5y": 1})

    assert view.facts["major_violations_5y"].value == 1


def test_risk_view_copies_the_body_type():
    view = _view(enrichment={"vehicle_body_type": "sports"})

    assert view.facts["vehicle_body_type"].value == "sports"


# ---------- statuses travel with the facts ----------


@pytest.mark.parametrize(("fact", "status"), STATUSES)
def test_risk_view_status(fact, status):
    assert _view().facts[fact].status == status


def test_risk_view_age_without_date_of_birth_is_missing():
    view = _view(intake={"date_of_birth": None})

    assert (view.facts["driver_age"].value, view.facts["driver_age"].status) == (None, "missing")


def test_risk_view_years_licensed_without_date_is_missing():
    view = _view(intake={"licensed_since": None})

    assert view.facts["years_licensed"].status == "missing"


def test_risk_view_vehicle_age_from_a_conflicting_year_is_conflicting():
    # A computed fact is only as good as the fact it comes from.
    conflict = a_conflict(field="vehicle_year", disclosed=2021, on_record=2018)

    view = _view(enrichment={"conflicts": [conflict]})

    assert view.facts["vehicle_age"].status == "conflicting"


def test_risk_view_unknown_record_count_is_missing():
    view = _view(enrichment={"violations_5y": None})

    assert view.facts["violations_5y"].status == "missing"


# ---------- values: the facts as the rulebook reads them ----------


def test_risk_view_values_maps_each_fact_to_its_value():
    values = _view(enrichment={"vehicle_body_type": "sports"}).values()

    assert (values["driver_age"], values["vehicle_body_type"]) == (40, "sports")
