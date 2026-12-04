"""Lookups: the three record sources code queries before enrichment. No model involved."""

import json

import pytest
from pydantic import ValidationError

from tests.builders import a_claim, a_vehicle_record, a_violation, an_mvr_record
from underwriting.lookups import Lookups

LICENCE = "D7654321"
VIN = "1HGCM82633A000002"


def _lookups(mvr=None, claims=None, vehicles=None):
    """Lookups built straight from dicts: the same data the JSON files hold."""
    return Lookups(mvr=mvr or {}, claims=claims or {}, vehicles=vehicles or {})


def _write_lookup_files(directory, mvr, claims, vehicles):
    for name, records in [("mvr", mvr), ("claims_history", claims), ("vehicles", vehicles)]:
        (directory / f"{name}.json").write_text(json.dumps(records))


# ---------- mvr ----------


def test_lookups_mvr_returns_licence_status():
    lookups = _lookups(mvr={LICENCE: an_mvr_record(license_status="suspended")})

    assert lookups.mvr(LICENCE).license_status == "suspended"


def test_lookups_mvr_returns_violation_type():
    lookups = _lookups(mvr={LICENCE: an_mvr_record(violations=[a_violation(type="dui")])})

    assert lookups.mvr(LICENCE).violations[0].type == "dui"


def test_lookups_mvr_unknown_licence_returns_none():
    # None means "no record found", which is different from a clean record.
    assert _lookups().mvr(LICENCE) is None


# ---------- claims ----------


def test_lookups_claims_returns_at_fault_flag():
    lookups = _lookups(claims={LICENCE: [a_claim(at_fault=True)]})

    assert lookups.claims(LICENCE)[0].at_fault is True


def test_lookups_claims_unknown_licence_returns_none():
    assert _lookups().claims(LICENCE) is None


# ---------- vehicle ----------


def test_lookups_vehicle_returns_body_type():
    lookups = _lookups(vehicles={VIN: a_vehicle_record(body_type="sports")})

    assert lookups.vehicle(VIN).body_type == "sports"


def test_lookups_vehicle_unknown_vin_returns_none():
    assert _lookups().vehicle(VIN) is None


# ---------- bad data fails at load, not mid-case ----------

INVALID_RECORDS = [
    {"id": "unknown-licence-status", "mvr": {LICENCE: an_mvr_record(license_status="expired?")}},
    {
        "id": "unknown-violation-type",
        "mvr": {LICENCE: an_mvr_record(violations=[a_violation(type="parking")])},
    },
    {"id": "negative-claim-amount", "claims": {LICENCE: [a_claim(amount_usd=-1)]}},
    {"id": "unexpected-vehicle-field", "vehicles": {VIN: a_vehicle_record(colour="red")}},
]


@pytest.mark.parametrize("case", INVALID_RECORDS, ids=lambda c: c["id"])
def test_lookups_invalid_record_raises_validation_error(case):
    with pytest.raises(ValidationError):
        _lookups(mvr=case.get("mvr"), claims=case.get("claims"), vehicles=case.get("vehicles"))


# ---------- from_dir ----------


def test_lookups_from_dir_reads_mvr_file(tmp_path):
    _write_lookup_files(tmp_path, {LICENCE: an_mvr_record(license_status="revoked")}, {}, {})

    assert Lookups.from_dir(tmp_path).mvr(LICENCE).license_status == "revoked"


def test_lookups_from_dir_reads_claims_history_file(tmp_path):
    _write_lookup_files(tmp_path, {}, {LICENCE: [a_claim(amount_usd=4200)]}, {})

    assert Lookups.from_dir(tmp_path).claims(LICENCE)[0].amount_usd == 4200


def test_lookups_from_dir_reads_vehicles_file(tmp_path):
    _write_lookup_files(tmp_path, {}, {}, {VIN: a_vehicle_record(year=2018)})

    assert Lookups.from_dir(tmp_path).vehicle(VIN).year == 2018
