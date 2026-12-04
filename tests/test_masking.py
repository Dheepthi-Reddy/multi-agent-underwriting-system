"""mask_identifiers: traces show what each agent received, without exposing who the applicant is.

The identifiers are known: they are the form's name, date of birth, licence number, VIN and
address. Each occurrence is partly masked (first 3 characters kept); everything else stays
readable, or the trace is no use to anyone.
"""

from pathlib import Path

import pytest

from tests.builders import a_form_section, an_application_form
from underwriting.applications import identifiers, load_application, parse_application
from underwriting.tracing import mask_identifiers

DATA = Path(__file__).resolve().parents[1] / "data" / "applications"
CASE_IDS = ["CASE-A", "CASE-B", "CASE-C"]

# The builder's identifiers, in the order identifiers() returns them.
BUILDER_IDENTIFIERS = [
    "Sam Lee",
    "1986-05-14",
    "D1234567",
    "4T1B11HK5MU000001",
    "12 Elm Street, San Francisco, CA 94107",
]

# Text that is not an identifier and must stay exactly as it is.
KEPT = [
    {"id": "mileage", "text": '"annual_mileage": 12000'},
    {"id": "vehicle", "text": "2021 Toyota Camry"},
    {"id": "licensed-since", "text": '"licensed_since": "2004-06-01"'},
    {"id": "claim", "text": '{"date": "2023-11-02", "at_fault": true, "amount_usd": 8400}'},
    {"id": "statement", "text": "I drive to the office on weekdays. No accidents."},
]


# ---------- identifiers(application) ----------


def test_identifiers_lists_name_birth_date_licence_vin_and_address():
    assert identifiers(parse_application(an_application_form())) == BUILDER_IDENTIFIERS


def test_identifiers_skip_a_blank_field():
    form = an_application_form(license=a_form_section("license", number=None))

    # Not even as the text "None": the list holds only real values.
    expected = [value for value in BUILDER_IDENTIFIERS if value != "D1234567"]

    assert identifiers(parse_application(form)) == expected


# ---------- mask_identifiers ----------


@pytest.mark.parametrize("secret", BUILDER_IDENTIFIERS)
def test_mask_identifiers_hides_identifier(secret):
    text = f"The applicant wrote: {secret}."

    assert secret not in mask_identifiers(text, BUILDER_IDENTIFIERS)


def test_mask_identifiers_keeps_first_three_characters():
    assert mask_identifiers("licence D1234567 (CA)", ["D1234567"]) == "licence D12***** (CA)"


def test_mask_identifiers_hides_every_occurrence():
    masked = mask_identifiers("D1234567 and again D1234567", ["D1234567"])

    assert masked == "D12***** and again D12*****"


def test_mask_identifiers_masks_longer_value_first():
    # The street is inside the address; masking it first would leave the rest of the address.
    address = "12 Elm Street, San Francisco"

    masked = mask_identifiers(address, ["12 Elm", address])

    assert masked == "12 *************************"


def test_mask_identifiers_without_identifiers_leaves_text_unchanged():
    assert mask_identifiers("Sam Lee, D1234567", []) == "Sam Lee, D1234567"


@pytest.mark.parametrize("case", KEPT, ids=lambda c: c["id"])
def test_mask_identifiers_leaves_non_identifier_unchanged(case):
    assert mask_identifiers(case["text"], BUILDER_IDENTIFIERS) == case["text"]


# ---------- the real mock applications ----------


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_mask_identifiers_hides_every_identifier_in_mock_application(case_id):
    # Even the raw form, masked, would expose nothing: a trace can never leak more than this.
    path = DATA / f"{case_id}.json"
    secrets = identifiers(load_application(path))

    masked = mask_identifiers(path.read_text(), secrets)

    assert [secret for secret in secrets if secret in masked] == []
