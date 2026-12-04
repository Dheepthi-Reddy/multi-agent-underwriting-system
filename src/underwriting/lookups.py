"""The record sources code queries before enrichment: MVR, claims history and vehicles (VIN).

Every record is validated when the lookups are built, so bad data fails at load, not mid-case.
A lookup that finds nothing returns None, which is different from a clean record.
"""

import json
from pathlib import Path

from underwriting.schemas import Claim, MVRRecord, VehicleRecord


class Lookups:
    def __init__(self, *, mvr, claims, vehicles):
        self._mvr = {licence: MVRRecord.model_validate(record) for licence, record in mvr.items()}
        self._claims = {
            licence: tuple(Claim.model_validate(claim) for claim in history)
            for licence, history in claims.items()
        }
        self._vehicles = {
            vin: VehicleRecord.model_validate(record) for vin, record in vehicles.items()
        }

    @classmethod
    def from_dir(cls, directory):
        """Read mvr.json, claims_history.json and vehicles.json from `directory`."""
        directory = Path(directory)

        def read(name):
            return json.loads((directory / f"{name}.json").read_text())

        return cls(mvr=read("mvr"), claims=read("claims_history"), vehicles=read("vehicles"))

    def mvr(self, license_number):
        return self._mvr.get(license_number)

    def claims(self, license_number):
        return self._claims.get(license_number)

    def vehicle(self, vin):
        return self._vehicles.get(vin)
