"""Client-side request budget: stay inside the API's requests-per-minute quota.

The Gemini free tier allows 15 generate requests per minute per model (measured:
the 16th request inside a minute returns 429 RESOURCE_EXHAUSTED with quota id
GenerateRequestsPerMinutePerProjectPerModel-FreeTier). A 429 costs a full model
round trip and then a ~60 s retry delay, so it is far cheaper to never send one.

One budget per model name, shared by every client in the process (the quota is per
project, not per client). Required calls wait for a slot; optional calls (speculation)
only go out when slots are left over, so they never delay a real one.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque


class RequestBudget:
    def __init__(self, rpm: int, window_s: float = 61.0):
        self.rpm = rpm  # 0 = unlimited
        self.window_s = window_s  # a second of margin over the server's minute
        self._sent: deque[float] = deque()
        self._lock = asyncio.Lock()

    def _trim(self, t: float) -> None:
        while self._sent and t - self._sent[0] >= self.window_s:
            self._sent.popleft()

    def free(self) -> int:
        """Requests that can go out right now without waiting."""
        if self.rpm <= 0:
            return 1_000_000
        self._trim(time.monotonic())
        return self.rpm - len(self._sent)

    def try_take(self, reserve: int = 0) -> bool:
        """Take a slot only if more than `reserve` slots would be left: for optional calls."""
        if self.rpm <= 0:
            return True
        if self.free() > reserve:
            self._sent.append(time.monotonic())
            return True
        return False

    async def take(self) -> float:
        """Wait for a slot (required calls). Returns the seconds waited."""
        if self.rpm <= 0:
            return 0.0
        t0 = time.monotonic()
        async with self._lock:
            while True:
                t = time.monotonic()
                self._trim(t)
                if len(self._sent) < self.rpm:
                    self._sent.append(t)
                    return t - t0
                await asyncio.sleep(self._sent[0] + self.window_s - t + 0.01)

    async def wait_for(self, n: int, timeout: float = 70.0) -> float:
        """Wait until at least n slots are free (the benchmark paces trials with this). Returns seconds waited."""
        t0 = time.monotonic()
        while self.rpm > 0 and self.free() < min(n, self.rpm) and time.monotonic() - t0 < timeout:
            await asyncio.sleep(0.25)
        return time.monotonic() - t0


_BUDGETS: dict[str, RequestBudget] = {}


def budget_for(model: str, rpm: int) -> RequestBudget:
    b = _BUDGETS.get(model)
    if b is None:
        b = _BUDGETS[model] = RequestBudget(rpm)
    b.rpm = rpm
    return b
