"""The backpressure primitive: a single-value, versioned mailbox.

Producers (the 30 FPS capture thread) overwrite the value. Consumers (the ~2 calls/s
model loop) always read the newest one. Nothing is ever queued, so a slow consumer
can never build a backlog, and memory stays bounded at one frame. This is the
"conflated channel" pattern used by market-data feeds and video pipelines.

Thread-safe for publishers. Async-friendly for consumers (`wait_newer`).
"""

from __future__ import annotations

import asyncio
import threading
from typing import Generic, TypeVar

T = TypeVar("T")


def _wake(fut: asyncio.Future) -> None:
    if not fut.done():
        fut.set_result(None)


class LatestSlot(Generic[T]):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: T | None = None
        self._version = 0
        self._taken_version = 0
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []
        self.published = 0
        self.dropped = 0  # published values that were overwritten before any consumer took them

    def publish(self, value: T) -> int:
        with self._lock:
            if self._version > self._taken_version:
                self.dropped += 1
            self._version += 1
            self._value = value
            self.published += 1
            version = self._version
            waiters, self._waiters = self._waiters, []
        for loop, fut in waiters:
            loop.call_soon_threadsafe(_wake, fut)
        return version

    def peek(self) -> tuple[int, T | None]:
        """Newest value without marking it consumed (used by guards and the HUD)."""
        with self._lock:
            return self._version, self._value

    def take(self) -> tuple[int, T | None]:
        """Newest value, marked consumed (used by the model loop; drives the drop counter)."""
        with self._lock:
            self._taken_version = self._version
            return self._version, self._value

    @property
    def version(self) -> int:
        return self._version

    async def wait_newer(self, version: int, timeout: float | None = None) -> tuple[int, T | None]:
        loop = asyncio.get_running_loop()
        while True:
            with self._lock:
                if self._version > version:
                    return self._version, self._value
                fut = loop.create_future()
                self._waiters.append((loop, fut))
            try:
                await asyncio.wait_for(fut, timeout)
            except TimeoutError:
                return self.peek()
