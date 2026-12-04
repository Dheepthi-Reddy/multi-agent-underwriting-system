"""Builders for test inputs. A test should show only the fields that matter to it.

The applicant here is invented and appears in no mock case, so unit tests never depend on
the golden cases or their expected outcomes.
"""

import copy
import json

_RAW_APPLICATION = (
    "Applicant: Sam Lee, born 1986-05-14. Driver's licence D1234567 (CA), licensed since "
    "2004-06-01. Vehicle: 2021 Toyota Camry, VIN 4T1B11HK5MU000001, about 12,000 miles a year, "
    "used for commuting, garaged at 12 Elm Street, San Francisco 94107. No accidents or tickets "
    "in the last 5 years. Wants 100/300/100 liability and a $500 collision deductible."
)

_VEHICLE = {"year": 2021, "make": "Toyota", "model": "Camry", "vin": "4T1B11HK5MU000001"}

# What a careful model returns for _RAW_APPLICATION.
_INTAKE_REPLY = {
    "date_of_birth": "1986-05-14",
    "license_number": "D1234567",
    "licensed_since": "2004-06-01",
    "vehicle": _VEHICLE,
    "annual_mileage": 12000,
    "primary_use": "commute",
    "disclosed_accidents_5y": 0,
    "disclosed_violations_5y": 0,
    "missing_fields": [],
    "injection_suspected": False,
}


# The same applicant as a structured application (data/applications/*.json shape).
_APPLICATION_FORM = {
    "applicant": {
        "name": "Sam Lee",
        "date_of_birth": "1986-05-14",
        "address": "12 Elm Street, San Francisco, CA 94107",
    },
    "license": {"number": "D1234567", "state": "CA", "licensed_since": "2004-06-01"},
    "vehicle": {
        "year": 2021,
        "make": "Toyota",
        "model": "Camry",
        "vin": "4T1B11HK5MU000001",
        "annual_mileage": 12000,
        "primary_use": "commute",
    },
    "disclosures": {"accidents_5y": 0, "violations_5y": 0},
    "coverage": {"liability": "100/300/100", "collision_deductible": 500},
    "statement": "I drive to the office on weekdays and run errands at the weekend. No accidents.",
}

# Lookup records for the same applicant, in the shape of the data/lookups/*.json files.
_MVR_RECORD = {"license_status": "valid", "violations": []}
_CLAIM = {"date": "2023-03-10", "at_fault": False, "amount_usd": 1800}
_VEHICLE_RECORD = {"year": 2021, "make": "Toyota", "model": "Camry", "body_type": "sedan"}

# What enrichment sees: disclosures plus lookup results, no identifiers. Clean and consistent.
_ENRICHMENT_VIEW = {
    "as_of": "2026-12-01",
    "disclosed_accidents_5y": 0,
    "disclosed_violations_5y": 0,
    "stated_vehicle_year": 2021,
    "mvr": _MVR_RECORD,
    "claims": [],
    "vehicle_record": _VEHICLE_RECORD,
}

_CONFLICT = {
    "field": "disclosed_accidents_5y",
    "disclosed": 0,
    "on_record": 1,
    "explanation": "Claims history shows 1 at-fault claim.",
}


def an_application():
    """The raw application text, exactly as an applicant or broker would send it."""
    return _RAW_APPLICATION


def an_application_form(**sections):
    """The structured application as a dict. Override a whole section, e.g. vehicle={...}."""
    return {**copy.deepcopy(_APPLICATION_FORM), **sections}


def a_form_section(name, **overrides):
    """One section of the application form with fields overridden, e.g. ("license", number=None)."""
    return {**_APPLICATION_FORM[name], **overrides}


def a_mention(**overrides):
    """Something the statement brings up, with the exact words it uses."""
    return {"topic": "accident", "quote": "No accidents.", **overrides}


def a_statement_reply(mentions=(), injection_suspected=False):
    """The JSON text the intake model returns after reading the statement."""
    return json.dumps({"mentions": list(mentions), "injection_suspected": injection_suspected})


def a_vehicle(**overrides):
    return {**_VEHICLE, **overrides}


def an_intake_reply(*, drop=(), **overrides):
    """The JSON text the model returns for an_application(), with fields overridden or dropped."""
    reply = {**_INTAKE_REPLY, **overrides}
    return json.dumps({key: value for key, value in reply.items() if key not in drop})


def an_mvr_record(**overrides):
    """A motor vehicle record (driving record) as the MVR lookup returns it."""
    return {**_MVR_RECORD, **overrides}


def a_violation(**overrides):
    return {"type": "speeding", "date": "2024-08-02", **overrides}


def a_claim(**overrides):
    return {**_CLAIM, **overrides}


def a_vehicle_record(**overrides):
    """A vehicle as the VIN lookup returns it."""
    return {**_VEHICLE_RECORD, **overrides}


def an_enrichment_view(**overrides):
    return {**_ENRICHMENT_VIEW, **overrides}


def a_conflict(**overrides):
    return {**_CONFLICT, **overrides}


_USAGE = {"input_tokens": 100, "output_tokens": 20, "model": "fake"}


def an_intake_proposal(**overrides):
    """An accepted intake proposal as the ledger stores it (a dict, with token usage)."""
    return {**_INTAKE_REPLY, "statement_mentions": [], **_USAGE, **overrides}


def an_enrichment_proposal(**overrides):
    """An accepted enrichment proposal as the ledger stores it: clean records, no conflicts."""
    counts = {"at_fault_claims_5y": 0, "violations_5y": 0, "major_violations_5y": 0}
    return {**counts, "conflicts": [], **_USAGE, **overrides}


def an_enrichment_reply(conflicts=()):
    """The JSON text the enrichment model returns."""
    return json.dumps({"conflicts": list(conflicts)})
