"""The gatekeeper: the only code that writes to a case's ledger."""


def submit(ledger, step, run_agent):
    raise NotImplementedError


def check_intake(proposal):
    raise NotImplementedError
