"""Applications: the structured form plus a free-text statement, checked by code at load."""

import json

import pytest
from pydantic import ValidationError

from tests.builders import a_form_section, an_application_form
from underwriting.applications import load_application, parse_application

# Forms code must refuse before any agent runs.
INVALID_FORMS = [
    {"id": "gender-field", "form": an_application_form(gender="female")},
    {"id": "unknown-vehicle-field", "form": an_application_form(
        vehicle=a_form_section("vehicle", colour="red"))},
    {"id": "negative-mileage", "form": an_application_form(
        vehicle=a_form_section("vehicle", annual_mileage=-500))},
    {"id": "mileage-in-words", "form": an_application_form(
        vehicle=a_form_section("vehicle", annual_mileage="about twelve thousand"))},
    {"id": "unknown-primary-use", "form": an_application_form(
        vehicle=a_form_section("vehicle", primary_use="racing"))},
    {"id": "negative-accident-count", "form": an_application_form(
        disclosures=a_form_section("disclosures", accidents_5y=-1))},
    {"id": "date-not-a-date", "form": an_application_form(
        applicant=a_form_section("applicant", date_of_birth="last spring"))},
    {"id": "no-statement", "form": {k: v for k, v in an_application_form().items()
                                    if k != "statement"}},
]


# ---------- parse_application ----------


def test_parse_application_reads_annual_mileage():
    form = an_application_form(vehicle=a_form_section("vehicle", annual_mileage=18500))

    assert parse_application(form).vehicle.annual_mileage == 18500


def test_parse_application_reads_licence_number():
    form = an_application_form(license=a_form_section("license", number="Z9876543"))

    assert parse_application(form).license.number == "Z9876543"


def test_parse_application_reads_the_statement():
    assert parse_application(an_application_form(statement="Clean record.")).statement == (
        "Clean record."
    )


def test_parse_application_missing_value_is_none():
    # A blank field is allowed in; intake marks it missing and RF-4 refers the case.
    form = an_application_form(license=a_form_section("license", number=None))

    assert parse_application(form).license.number is None


@pytest.mark.parametrize("case", INVALID_FORMS, ids=lambda c: c["id"])
def test_parse_application_invalid_form_raises_validation_error(case):
    with pytest.raises(ValidationError):
        parse_application(case["form"])


# ---------- load_application ----------


def test_load_application_reads_a_json_file(tmp_path):
    path = tmp_path / "CASE-T.json"
    path.write_text(json.dumps(an_application_form(statement="Read from disk.")))

    assert load_application(path).statement == "Read from disk."
