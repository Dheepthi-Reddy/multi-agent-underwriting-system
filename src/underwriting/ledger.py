"""The append-only history of one case. Only the gatekeeper appends; nothing is ever changed.

With a path, every entry is also written as one JSON line (runs/<case_id>.jsonl), and reopening
the file resumes the case where it stopped.
"""

import copy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

EntryKind = Literal["accepted", "rejected", "escalated"]


class Entry(BaseModel):
    """One thing that happened to a case. Frozen: it cannot be changed once written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int
    case_id: str
    at: datetime
    step: str
    kind: EntryKind
    data: dict[str, Any]


class Ledger:
    def __init__(self, case_id, *, path=None, clock=None):
        self.case_id = case_id
        self._path = Path(path) if path else None
        self._clock = clock or (lambda: datetime.now(UTC))
        self._entries = []
        if self._path and self._path.exists():
            lines = self._path.read_text().splitlines()
            self._entries = [Entry.model_validate_json(line) for line in lines if line.strip()]

    @property
    def entries(self):
        """A tuple, so callers can read the history but not remove or reorder it."""
        return tuple(self._entries)

    def append(self, *, step, kind, data):
        entry = Entry(
            seq=len(self._entries) + 1,
            case_id=self.case_id,
            at=self._clock(),
            step=step,
            kind=kind,
            data=copy.deepcopy(data),
        )
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a") as file:
                file.write(entry.model_dump_json() + "\n")
        self._entries.append(entry)
        return entry
