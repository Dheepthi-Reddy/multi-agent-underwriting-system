"""The case record: the current state of one case, rebuilt from its ledger and never stored."""


class CaseRecord:
    @classmethod
    def from_entries(cls, entries):
        raise NotImplementedError
