"""The append-only history of one case. Only the gatekeeper appends; nothing is ever changed."""


class Ledger:
    def __init__(self, case_id, *, path=None, clock=None):
        raise NotImplementedError
