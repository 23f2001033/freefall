"""A committed user instruction and everything that happened while serving it."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .core.telemetry import now

_ids = itertools.count(1)


@dataclass(eq=False)
class Task:
    instruction: str
    intent_version: int = 0
    t_speech_end: float | None = None  # last speech sample of the utterance (the user's "last word")
    t_commit: float = field(default_factory=now)  # when end of turn was declared
    context: str = ""  # previous instruction, for corrections like "no, the other one"
    id: int = field(default_factory=lambda: next(_ids))
    status: str = "active"  # active | done | cancelled | failed
    history: list[str] = field(default_factory=list)
    calls: int = 0
    first_dispatch_t: float | None = None
    done_t: float | None = None
    resolved_calls: set[int] = field(default_factory=set)  # calls that ended with wait/watch/done

    @property
    def active(self) -> bool:
        return self.status == "active"

    def cancel(self) -> None:
        if self.status == "active":
            self.status = "cancelled"
            self.done_t = now()

    def finish(self, status: str = "done") -> None:
        if self.status == "active":
            self.status = status
            self.done_t = now()
