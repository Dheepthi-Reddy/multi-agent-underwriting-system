"""Builders for test inputs. A test should show only the fields that matter to it.

The applicant here is invented and appears in no mock case, so unit tests never depend on
the golden cases or their expected outcomes.
"""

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


def an_application():
    """The raw application text, exactly as an applicant or broker would send it."""
    return _RAW_APPLICATION


def a_vehicle(**overrides):
    return {**_VEHICLE, **overrides}


def an_intake_reply(*, drop=(), **overrides):
    """The JSON text the model returns for an_application(), with fields overridden or dropped."""
    reply = {**_INTAKE_REPLY, **overrides}
    return json.dumps({key: value for key, value in reply.items() if key not in drop})
