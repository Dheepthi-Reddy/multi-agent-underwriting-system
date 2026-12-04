"""The record sources code queries before enrichment: MVR, claims history and vehicles (VIN)."""


class Lookups:
    def __init__(self, *, mvr, claims, vehicles):
        raise NotImplementedError

    @classmethod
    def from_dir(cls, directory):
        raise NotImplementedError
