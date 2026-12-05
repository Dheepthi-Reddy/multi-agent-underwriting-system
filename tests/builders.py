"""Builders for test inputs. A test should show only the fields that matter to it.

The applicant here is invented and appears in no mock case, so unit tests never depend on
the golden cases or their expected outcomes.
"""

import copy
import json

_VEHICLE = {"year": 2021, "make": "Toyota", "model": "Camry", "vin": "4T1B11HK5MU000001"}

# The facts intake reads from _APPLICATION_FORM, under the case record's names.
_INTAKE_FACTS = {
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


# The applicant as a structured application (data/applications/*.json shape).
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


# A model config in the shape of config/models.toml, with made-up model ids so unit tests
# never depend on the real models or today's prices.
_MODEL_CONFIG = {
    "pricing": {
        "checked_on": "2026-12-04",
        "batch_discount": 0.5,
    },
    "providers": {
        "anthropic": {
            "api_key_env": "ANTHROPIC_API_KEY",
            "pricing_source": "https://platform.claude.com/docs/en/about-claude/pricing",
        },
    },
    "retry": {
        "primary_attempts": 3,
        "backoff_base_s": 0.5,
        "runs_per_step": 2,
    },
    "models": {
        "fake-sonnet": {
            "input_per_mtok": 2.0,
            "output_per_mtok": 10.0,
            "cache_read_per_mtok": 0.1,
            "max_tokens": 1024,
            "thinking": "between_tools",
        },
        "fake-opus": {
            "input_per_mtok": 4.0,
            "output_per_mtok": 20.0,
            "cache_read_per_mtok": 0.2,
            "max_tokens": 4096,
        },
    },
    "tiers": {
        "fast": {
            "primary": "fake-sonnet",
            "fallback": "fake-opus",
            "effort": "low",
            "timeout_s": 30,
        },
        "strong": {
            "primary": "fake-opus",
            "fallback": "fake-sonnet",
            "effort": "medium",
            "timeout_s": 60,
        },
    },
    "agents": {
        "intake": "fast",
        "enrichment": "fast",
        "risk_scoring": "strong",
        "recommendation": "strong",
    },
}


def a_model_config():
    """The model config as a dict: one provider, two priced models, retry settings, a fast and a
    strong tier, four agents."""
    return copy.deepcopy(_MODEL_CONFIG)


def a_model_config_with(path, value):
    """The model config with one value set, by dotted path, e.g. ("tiers.fast.effort", "high")."""
    config = a_model_config()
    *parents, key = path.split(".")
    _walk(config, parents)[key] = value
    return config


def a_model_config_with_last_resort(path=None, value=None):
    """The model config plus an OpenAI model that each tier tries last, after both Claude
    models. Optionally with one more value set by dotted path, as in a_model_config_with."""
    config = a_model_config()
    config["providers"]["openai"] = {
        "api_key_env": "OPENAI_API_KEY",
        "pricing_source": "https://developers.openai.com/api/docs/pricing",
    }
    config["models"]["fake-gpt"] = {
        "provider": "openai",
        "input_per_mtok": 2.0,
        "output_per_mtok": 10.0,
        "cache_read_per_mtok": 0.1,
        "max_tokens": 8192,
    }
    for tier in config["tiers"].values():
        tier["last_resort"] = "fake-gpt"
    if path is not None:
        *parents, key = path.split(".")
        _walk(config, parents)[key] = value
    return config


def a_model_config_with_azure_last_resort(path=None, value=None):
    """The model config plus an Azure OpenAI deployment that each tier tries last. Azure needs
    an endpoint (read from the variable base_url_env names) and a deployment name."""
    config = a_model_config()
    config["providers"]["azure_openai"] = {
        "api_key_env": "AZURE_OPENAI_API_KEY",
        "base_url_env": "AZURE_OPENAI_ENDPOINT",
        "pricing_source": "https://azure.microsoft.com/en-us/pricing/details/azure-openai/",
    }
    config["models"]["fake-azure-gpt"] = {
        "provider": "azure_openai",
        "deployment": "uw-gpt",
        "input_per_mtok": 2.0,
        "output_per_mtok": 10.0,
        "cache_read_per_mtok": 0.2,
        "max_tokens": 8192,
    }
    for tier in config["tiers"].values():
        tier["last_resort"] = "fake-azure-gpt"
    if path is not None:
        *parents, key = path.split(".")
        _walk(config, parents)[key] = value
    return config


def a_model_config_without(path):
    """The model config with one key removed, by dotted path, e.g. "pricing.checked_on"."""
    config = a_model_config()
    *parents, key = path.split(".")
    del _walk(config, parents)[key]
    return config


# A rulebook in the shape of config/rulebook.toml: the real bands, two invented factors.
_RULEBOOK = {
    "bands": {"low": 39, "medium": 69, "high": 100},
    "rules": {"refer_licensed_under_years": 1},
    "factors": {
        "young_driver": {
            "description": "Driver under 25",
            "when": {"fact": "driver_age", "op": "<", "value": 25},
            "weight": [15, 25],
        },
        "sports_car": {
            "description": "High-performance vehicle",
            "when": {"fact": "vehicle_body_type", "op": "in", "value": ["sports"]},
            "weight": [10, 20],
        },
    },
}


def a_rulebook():
    """The rulebook as a dict: three bands and two factors."""
    return copy.deepcopy(_RULEBOOK)


def a_rulebook_with(path, value):
    """The rulebook with one value set, by dotted path, e.g. ("bands.low", 50)."""
    rulebook = a_rulebook()
    *parents, key = path.split(".")
    _walk(rulebook, parents)[key] = value
    return rulebook


def a_rulebook_without(path):
    """The rulebook with one key removed, by dotted path, e.g. "factors.sports_car.weight"."""
    rulebook = a_rulebook()
    *parents, key = path.split(".")
    del _walk(rulebook, parents)[key]
    return rulebook


def _walk(data, keys):
    for key in keys:
        data = data[key]
    return data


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
    return {**_INTAKE_FACTS, "statement_mentions": [], **_USAGE, **overrides}


def an_enrichment_proposal(**overrides):
    """An accepted enrichment proposal as the ledger stores it: clean records, no conflicts."""
    counts = {"at_fault_claims_5y": 0, "violations_5y": 0, "major_violations_5y": 0}
    records = {**counts, "vehicle_body_type": "sedan", "license_status": "valid"}
    return {**records, "conflicts": [], **_USAGE, **overrides}


# What risk scoring sees for the builders' applicant: clean, nothing that triggers a factor.
_RISK_FACTS = {
    "driver_age": {"value": 40, "status": "self_reported"},
    "years_licensed": {"value": 22, "status": "self_reported"},
    "vehicle_age": {"value": 5, "status": "self_reported"},
    "vehicle_body_type": {"value": "sedan", "status": "verified"},
    "annual_mileage": {"value": 12000, "status": "self_reported"},
    "primary_use": {"value": "commute", "status": "self_reported"},
    "at_fault_claims_5y": {"value": 0, "status": "verified"},
    "violations_5y": {"value": 0, "status": "verified"},
    "major_violations_5y": {"value": 0, "status": "verified"},
}


def a_risk_view(statuses=None, **values):
    """The risk view as a dict. Set values by fact id; set statuses with statuses={...}."""
    facts = copy.deepcopy(_RISK_FACTS)
    for fact_id, value in values.items():
        facts[fact_id]["value"] = value
    for fact_id, status in (statuses or {}).items():
        facts[fact_id]["status"] = status
    return {"as_of": "2026-12-01", "facts": facts}


def a_scored_factor(**overrides):
    """One factor as the risk model weighs it: young_driver, within its 15-25 range."""
    return {
        "factor": "young_driver",
        "weight": 20,
        "cites": ["driver_age"],
        "reason": "The driver is 22.",
        **overrides,
    }


def a_risk_reply(factors=()):
    """The JSON text the risk scoring model returns."""
    return json.dumps({"factors": list(factors)})


def a_risk_proposal(**overrides):
    """An accepted risk proposal as the ledger stores it: no factors, score 0, band low."""
    return {"factors": [], "score": 0, "band": "low", **_USAGE, **overrides}


def a_recommendation_view(
    statuses=None, conflicts=(), injection_suspected=False, score=0, band="low", **values
):
    """What recommendation sees: the risk facts plus licence status, the risk result, the
    conflicts and the injection flag. Clean and low risk unless overridden."""
    risk_view = a_risk_view(statuses=statuses)
    facts = {**risk_view["facts"], "license_status": {"value": "valid", "status": "verified"}}
    for fact_id, value in values.items():
        facts[fact_id]["value"] = value
        if value is None:
            facts[fact_id]["status"] = "missing"
    return {
        "facts": facts,
        "score": score,
        "band": band,
        "factors": [],
        "conflicts": list(conflicts),
        "injection_suspected": injection_suspected,
    }


def a_recommendation_reply(decision="approve", rationale="Clean record.", cites=("driver_age",)):
    """The JSON text the recommendation model returns."""
    return json.dumps({"decision": decision, "rationale": rationale, "cites": list(cites)})


def a_recommendation_proposal(**overrides):
    """An accepted recommendation as the ledger stores it: approve, no rules fired."""
    return {
        "decision": "approve",
        "model_decision": "approve",
        "rules": [],
        "rationale": "Clean record.",
        "cites": ["driver_age"],
        **_USAGE,
        **overrides,
    }


def an_enrichment_reply(conflicts=()):
    """The JSON text the enrichment model returns."""
    return json.dumps({"conflicts": list(conflicts)})
