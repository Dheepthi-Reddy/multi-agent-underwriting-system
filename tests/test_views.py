"""Views: each agent sees only its declared fields. Code runs lookups; identifiers stay out."""

from datetime import UTC, date, datetime

from tests.builders import a_claim, a_vehicle, a_vehicle_record, an_intake_proposal, an_mvr_record
from underwriting.ledger import Ledger
from underwriting.lookups import Lookups
from underwriting.record import CaseRecord
from underwriting.views import enrichment_view

# The builders' applicant: these identifiers are in the record, and must never be in a view.
LICENCE = "D1234567"
VIN = "4T1B11HK5MU000001"
AS_OF = date(2026, 12, 1)


class _LookupsThatMustNotRun:
    """Fails the test if any lookup is made: for cases where there is nothing to look up."""

    def mvr(self, license_number):
        raise AssertionError(f"MVR lookup made with {license_number!r}")

    def claims(self, license_number):
        raise AssertionError(f"claims lookup made with {license_number!r}")

    def vehicle(self, vin):
        raise AssertionError(f"vehicle lookup made with {vin!r}")


def _record(**intake_overrides):
    ledger = Ledger("CASE-T", clock=lambda: datetime(2026, 12, 1, tzinfo=UTC))
    ledger.append(step="intake", kind="accepted", data=an_intake_proposal(**intake_overrides))
    return CaseRecord.from_entries(ledger.entries)


def _lookups(mvr=None, claims=None, vehicles=None):
    return Lookups(
        mvr=mvr if mvr is not None else {LICENCE: an_mvr_record()},
        claims=claims if claims is not None else {LICENCE: [a_claim()]},
        vehicles=vehicles if vehicles is not None else {VIN: a_vehicle_record()},
    )


def _view(record=None, lookups=None):
    return enrichment_view(record or _record(), lookups or _lookups(), as_of=AS_OF)


# ---------- declared fields only ----------


def test_enrichment_view_has_exactly_the_declared_fields():
    # Adding a field to what enrichment sees must be a deliberate change to this test.
    assert set(_view().model_dump()) == {
        "as_of",
        "disclosed_accidents_5y",
        "disclosed_violations_5y",
        "stated_vehicle_year",
        "mvr",
        "claims",
        "vehicle_record",
    }


def test_enrichment_view_contains_no_licence_number():
    assert LICENCE not in _view().model_dump_json()


def test_enrichment_view_contains_no_vin():
    assert VIN not in _view().model_dump_json()


# ---------- facts from the record ----------


def test_enrichment_view_takes_disclosed_accidents_from_the_record():
    assert _view(record=_record(disclosed_accidents_5y=2)).disclosed_accidents_5y == 2


def test_enrichment_view_takes_stated_vehicle_year_from_the_record():
    record = _record(vehicle=a_vehicle(year=2019))

    assert _view(record=record).stated_vehicle_year == 2019


def test_enrichment_view_carries_as_of():
    assert _view().as_of == AS_OF


# ---------- lookups run by code ----------


def test_enrichment_view_looks_up_the_mvr_by_licence_number():
    lookups = _lookups(mvr={LICENCE: an_mvr_record(license_status="suspended")})

    assert _view(lookups=lookups).mvr.license_status == "suspended"


def test_enrichment_view_looks_up_claims_by_licence_number():
    lookups = _lookups(claims={LICENCE: [a_claim(amount_usd=7300)]})

    assert _view(lookups=lookups).claims[0].amount_usd == 7300


def test_enrichment_view_looks_up_the_vehicle_by_vin():
    lookups = _lookups(vehicles={VIN: a_vehicle_record(body_type="sports")})

    assert _view(lookups=lookups).vehicle_record.body_type == "sports"


def test_enrichment_view_unknown_licence_has_no_mvr():
    assert _view(lookups=_lookups(mvr={"OTHER": an_mvr_record()})).mvr is None


def test_enrichment_view_licence_without_claims_history_has_no_claims():
    # No history found is unknown, not an empty (clean) history.
    assert _view(lookups=_lookups(claims={"OTHER": [a_claim()]})).claims is None


def test_enrichment_view_missing_identifiers_run_no_lookup():
    # No licence number or VIN means no lookup at all, not a lookup of None.
    record = _record(license_number=None, vehicle=a_vehicle(vin=None))

    view = enrichment_view(record, _LookupsThatMustNotRun(), as_of=AS_OF)

    assert view.mvr is None


def test_enrichment_view_missing_licence_number_has_no_mvr():
    assert _view(record=_record(license_number=None)).mvr is None


def test_enrichment_view_missing_licence_number_has_no_claims():
    assert _view(record=_record(license_number=None)).claims is None


def test_enrichment_view_missing_vin_has_no_vehicle_record():
    record = _record(vehicle=a_vehicle(vin=None))

    assert _view(record=record).vehicle_record is None
