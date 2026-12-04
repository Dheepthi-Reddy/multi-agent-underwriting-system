"""mask_identifiers: traces show what each agent received, without exposing who the applicant is.

Identifiers are partly masked (first 3 characters kept): name, date of birth, licence number,
VIN and address. Everything else stays readable, or the trace is no use to anyone.
"""

from pathlib import Path

import pytest

from tests.builders import an_application, an_intake_reply
from underwriting.tracing import mask_identifiers

DATA = Path(__file__).resolve().parents[1] / "data" / "applications"

# Text in which each identifier appears, and the identifier that must not survive masking.
HIDDEN = [
    {"id": "name", "text": "Applicant: Sam Lee, born 1986-05-14.", "secret": "Sam Lee"},
    {"id": "surname", "text": "Applicant: Sam Lee, born 1986-05-14.", "secret": "Lee"},
    {"id": "date-of-birth", "text": "Applicant: Sam Lee, born 1986-05-14.", "secret": "1986-05-14"},
    {"id": "licence-in-text", "text": "Driver's licence D1234567 (CA)", "secret": "D1234567"},
    {"id": "vin-in-text", "text": "VIN 4T1B11HK5MU000001, about", "secret": "4T1B11HK5MU000001"},
    {"id": "street", "text": "garaged at 12 Elm Street, San Francisco", "secret": "Elm Street"},
    {"id": "zip-code", "text": "garaged at 12 Elm Street, San Francisco 94107.", "secret": "94107"},
    {"id": "licence-in-json", "text": an_intake_reply(), "secret": "D1234567"},
    {"id": "vin-in-json", "text": an_intake_reply(), "secret": "4T1B11HK5MU000001"},
    {"id": "date-of-birth-in-json", "text": an_intake_reply(), "secret": "1986-05-14"},
]

# Text that is not an identifier and must stay as it is, so the trace stays legible.
KEPT = [
    {"id": "mileage-in-text", "text": "about 12,000 miles a year"},
    {"id": "mileage-in-json", "text": '"annual_mileage": 12000'},
    {"id": "vehicle", "text": "Vehicle: 2021 Toyota Camry"},
    {"id": "licensed-since", "text": '"licensed_since": "2004-06-01"'},
    {"id": "claim-date", "text": '{"date": "2023-11-02", "at_fault": true, "amount_usd": 8400}'},
    {"id": "disclosures", "text": "No accidents or tickets in the last 5 years."},
]

# The real mock applications: every identifier in them must be hidden.
MOCK_IDENTIFIERS = [
    {"case": "CASE-A", "secrets": ["Taylor Brooks", "1986-01-17", "B4820193", "1HGCV1F30MA000101",
                                   "Orchard Lane", "95818"]},
    {"case": "CASE-B", "secrets": ["Jordan Reyes", "2004-03-22", "C7730415", "1FA6P8CF0P5000202",
                                   "Harbor View Road", "90802"]},
    {"case": "CASE-C", "secrets": ["Alex Morgan", "1991-08-09", "E5096271", "4S4BSANC0K3000303",
                                   "Cedar Court", "93704"]},
]
MOCK_ROWS = [(row["case"], secret) for row in MOCK_IDENTIFIERS for secret in row["secrets"]]


# ---------- identifiers are hidden ----------


@pytest.mark.parametrize("case", HIDDEN, ids=lambda c: c["id"])
def test_mask_identifiers_hides_identifier(case):
    assert case["secret"] not in mask_identifiers(case["text"])


def test_mask_identifiers_keeps_first_three_characters():
    assert mask_identifiers('"license_number": "D1234567"') == '"license_number": "D12*****"'


def test_mask_identifiers_hides_every_identifier_in_the_builder_application():
    masked = mask_identifiers(an_application())

    assert [secret for secret in ["Sam Lee", "D1234567", "Elm Street"] if secret in masked] == []


@pytest.mark.parametrize(("case_id", "secret"), MOCK_ROWS, ids=[f"{c}-{s}" for c, s in MOCK_ROWS])
def test_mask_identifiers_hides_identifier_in_mock_application(case_id, secret):
    assert secret not in mask_identifiers((DATA / f"{case_id}.txt").read_text())


# ---------- everything else stays readable ----------


@pytest.mark.parametrize("case", KEPT, ids=lambda c: c["id"])
def test_mask_identifiers_leaves_non_identifier_unchanged(case):
    assert mask_identifiers(case["text"]) == case["text"]
