"""Views: what each agent may see, built from the case record when its step starts.

Code runs the lookups with the identifiers in the record; the view holds only the results.
A missing identifier means no lookup and a result of None, never a clean record.
"""

from underwriting.schemas import EnrichmentView


def enrichment_view(record, lookups, *, as_of):
    licence = _value(record, "license_number")
    vin = _value(record, "vehicle.vin")
    claims = lookups.claims(licence) if licence else None
    return EnrichmentView(
        as_of=as_of,
        disclosed_accidents_5y=_value(record, "disclosed_accidents_5y"),
        disclosed_violations_5y=_value(record, "disclosed_violations_5y"),
        stated_vehicle_year=_value(record, "vehicle.year"),
        mvr=lookups.mvr(licence) if licence else None,
        claims=None if claims is None else list(claims),
        vehicle_record=lookups.vehicle(vin) if vin else None,
    )


def _value(record, fact_id):
    fact = record.facts.get(fact_id)
    return fact.value if fact else None
