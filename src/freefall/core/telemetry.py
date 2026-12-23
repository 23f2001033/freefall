"""Low-overhead tracing shared by every loop.

Each loop records *spans* (with duration) and *instants* on its own track.
The events export to Chrome Trace JSON, which Perfetto (ui.perfetto.dev) opens
directly, so you can see observe / listen / infer / execute overlapping on one
timeline. The benchmark harness subscribes to the same events to get its timestamps.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

Event = dict[str, Any]


def now() -> float:
    """Monotonic seconds. Every timestamp in the process uses this clock."""
    return time.perf_counter()


class Span:
    __slots__ = ("_tel", "name", "track", "t0", "args", "_open")

    def __init__(self, tel: Telemetry, name: str, track: str, args: dict[str, Any]):
        self._tel, self.name, self.track, self.args = tel, name, track, args
        self.t0 = now()
        self._open = True

    def end(self, **more: Any) -> float:
        if not self._open:
            return 0.0
        self._open = False
        t1 = now()
        self.args.update(more)
        self._tel._record(
            {"ph": "X", "name": self.name, "track": self.track, "t": self.t0, "dur": t1 - self.t0, "args": self.args}
        )
        return t1 - self.t0


class Telemetry:
    def __init__(self, max_events: int = 500_000):
        self.t0 = now()
        self._events: deque[Event] = deque(maxlen=max_events)
        self._lock = threading.Lock()
        self._subs: list[Callable[[Event], None]] = []
        self.counters: dict[str, float] = {}

    # recording
    def _record(self, ev: Event) -> None:
        with self._lock:
            self._events.append(ev)
            subs = list(self._subs)
        for cb in subs:
            try:
                cb(ev)
            except Exception:  # a broken subscriber must never break a hot loop
                pass

    def instant(self, name: str, track: str = "main", t: float | None = None, **args: Any) -> None:
        self._record({"ph": "i", "name": name, "track": track, "t": now() if t is None else t, "args": args})

    def begin(self, name: str, track: str = "main", **args: Any) -> Span:
        return Span(self, name, track, args)

    @contextmanager
    def span(self, name: str, track: str = "main", **args: Any):
        s = Span(self, name, track, args)
        try:
            yield s
        finally:
            s.end()

    def count(self, key: str, inc: float = 1.0) -> None:
        with self._lock:
            self.counters[key] = self.counters.get(key, 0.0) + inc

    def subscribe(self, cb: Callable[[Event], None]) -> Callable[[], None]:
        with self._lock:
            self._subs.append(cb)

        def unsubscribe() -> None:
            with self._lock:
                if cb in self._subs:
                    self._subs.remove(cb)

        return unsubscribe

    def events(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    # export
    def export_chrome(self, path: str | Path, since: float | None = None) -> Path:
        """Write a Chrome Trace Event file (open in ui.perfetto.dev or chrome://tracing)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tracks: dict[str, int] = {}
        out: list[dict[str, Any]] = []
        for ev in self.events():
            if since is not None and ev["t"] < since:
                continue
            tid = tracks.setdefault(ev["track"], len(tracks) + 1)
            rec: dict[str, Any] = {
                "name": ev["name"],
                "ph": ev["ph"],
                "ts": (ev["t"] - self.t0) * 1e6,
                "pid": 1,
                "tid": tid,
                "args": _jsonable(ev.get("args", {})),
            }
            if ev["ph"] == "X":
                rec["dur"] = ev["dur"] * 1e6
            else:
                rec["s"] = "t"
            out.append(rec)
        for name, tid in tracks.items():
            out.append({"name": "thread_name", "ph": "M", "pid": 1, "tid": tid, "args": {"name": name}})
        path.write_text(json.dumps({"traceEvents": out, "displayTimeUnit": "ms"}))
        return path


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out
