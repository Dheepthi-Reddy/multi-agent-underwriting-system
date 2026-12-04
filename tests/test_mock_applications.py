"""The three mock cases and their lookup data set up the outcomes the design expects.

A (clean, 2021 sedan) -> approve. B (DUI, 2 at-fault claims, sports car) -> deny on score.
C (discloses 0 accidents, 1 at-fault claim on record) -> refer via RF-2.
These tests check the data, not the pipeline: if they fail, a demo run would prove nothing.
"""

from functools import cache
from pathlib import Path

import pytest

from underwriting.applications import load_application
from underwriting.lookups import Lookups

DATA = Path(__file__).resolve().parents[1] / "data"

CASES = [
    {"id": "CASE-A", "licence": "B4820193", "vin": "1HGCV1F30MA000101"},
    {"id": "CASE-B", "licence": "C7730415", "vin": "1FA6P8CF0P5000202"},
    {"id": "CASE-C", "licence": "E5096271", "vin": "4S4BSANC0K3000303"},
]
BY_ID = {case["id"]: case for case in CASES}


@cache
def _lookups():
    return Lookups.from_dir(DATA / "lookups")


def _application(case_id):
    return load_application(DATA / "applications" / f"{case_id}.json")


def _at_fault_claims(case_id):
    return [claim for claim in _lookups().claims(BY_ID[case_id]["licence"]) if claim.at_fault]


# ---------- every case: the application and the records line up ----------


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_mock_application_states_its_licence_number(case):
    assert _application(case["id"]).license.number == case["licence"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_mock_application_states_its_vin(case):
    assert _application(case["id"]).vehicle.vin == case["vin"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_mock_application_has_a_statement(case):
    assert _application(case["id"]).statement.strip() != ""


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_mock_application_licence_has_an_mvr_record(case):
    assert _lookups().mvr(case["licence"]) is not None


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_mock_application_vin_has_a_vehicle_record(case):
    assert _lookups().vehicle(case["vin"]) is not None


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_mock_application_licence_is_valid(case):
    # No mock case may trip KO-1: B must be denied on its score, not by the knock-out rule.
    assert _lookups().mvr(case["licence"]).license_status == "valid"


# ---------- CASE-A: clean ----------


def test_case_a_mvr_has_no_violations():
    assert _lookups().mvr(BY_ID["CASE-A"]["licence"]).violations == []


def test_case_a_has_no_at_fault_claims():
    assert _at_fault_claims("CASE-A") == []


# ---------- CASE-B: high risk ----------


def test_case_b_discloses_two_accidents():
    # B is honest, so its deny comes from the score, not from a conflict (RF-2).
    assert _application("CASE-B").disclosures.accidents_5y == 2


def test_case_b_mvr_has_a_dui():
    violations = _lookups().mvr(BY_ID["CASE-B"]["licence"]).violations

    assert "dui" in [violation.type for violation in violations]


def test_case_b_has_two_at_fault_claims():
    assert len(_at_fault_claims("CASE-B")) == 2


def test_case_b_vehicle_is_a_sports_car():
    assert _lookups().vehicle(BY_ID["CASE-B"]["vin"]).body_type == "sports"


# ---------- CASE-C: disclosure conflicts with the record ----------


def test_case_c_application_discloses_no_accidents():
    assert _application("CASE-C").disclosures.accidents_5y == 0


def test_case_c_has_one_at_fault_claim():
    assert len(_at_fault_claims("CASE-C")) == 1
