"""The observe loop (Q1: backpressure).

A dedicated thread captures at up to `fps`. A frame is published to the
single-slot mailbox only when a tile changed, so an idle screen costs no work
and a 30 FPS producer never backs up behind a ~2 calls/s consumer. The thread
also tracks *settledness* (no change for `settle_ms`). On settle it pre-encodes
the newest frame, so the next model call finds the JPEG already built.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np

from ..core.slot import LatestSlot
from ..core.telemetry import Telemetry, now
from .capture import ScreenSource
from .change import ChangeDetector, downscale_gray
from .frame import Frame


class Observer:
    def __init__(
        self,
        source_factory: Callable[[], ScreenSource],
        slot: LatestSlot[Frame],
        tel: Telemetry,
        fps: int = 30,
        settle_ms: int = 150,
        detector: ChangeDetector | None = None,
        significant_tiles: int = 3,
        preencode: tuple[int, int] | None = (1280, 80),
    ):
        self._factory = source_factory
        self.slot = slot
        self.tel = tel
        self.period = 1.0 / fps
        self.settle_s = settle_ms / 1000
        self.det = detector or ChangeDetector()
        self.significant_tiles = significant_tiles
        self.preencode = preencode
        self.on_change: Callable[[Frame, bool], None] | None = None  # (frame, significant)
        self.on_settle: Callable[[Frame], None] | None = None
        # screen rects (x0, y0, x1, y1) painted flat before diffing, so the agent never sees them
        # (the HUD when it is left visible to screen recorders)
        self.masks: list[tuple[int, int, int, int]] = []
        self.mask_bgr: tuple[int, int, int] = (24, 20, 17)

        self.captured = 0  # raw frames delivered by the OS
        self.unchanged = 0  # delivered but below the change threshold
        self.last_change_t = 0.0
        self.last_significant_t = 0.0
        self.settled = False
        self.source_name = "?"
        self._seq = 0
        self._ref: np.ndarray | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="observe", daemon=True)
        self.error: BaseException | None = None

    def start(self, timeout: float = 5.0) -> None:
        self._thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError("observer did not produce a first frame")
        if self.error:
            raise self.error

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _publish(self, raw: np.ndarray, small: np.ndarray, grid: np.ndarray, t: float) -> Frame:
        self._seq += 1
        ratio = float(grid.mean()) if grid.size else 0.0
        frame = Frame(seq=self._seq, t=t, bgr=raw, small=small, dirty=grid, change_ratio=ratio)
        self.slot.publish(frame)
        self._ref = small
        return frame

    def _run(self) -> None:
        try:
            src = self._factory()
            self.source_name = src.name
        except BaseException as e:  # surface init errors to start()
            self.error = e
            self._ready.set()
            return
        next_t = time.perf_counter()
        try:
            while not self._stop.is_set():
                raw = src.grab()
                t = now()
                if raw is not None:
                    self.captured += 1
                    if self.masks:
                        raw = self._mask(raw)
                    small = downscale_gray(raw)
                    if self._ref is None or self._ref.shape != small.shape:
                        frame = self._publish(raw, small, self.det.all_dirty(small), t)
                        self.last_change_t = self.last_significant_t = t
                        self.settled = False
                        self._ready.set()
                        if self.on_change:
                            self.on_change(frame, True)
                    else:
                        grid = self.det.compare(self._ref, small)
                        n = int(grid.sum())
                        if n:
                            frame = self._publish(raw, small, grid, t)
                            significant = n >= self.significant_tiles
                            self.last_change_t = t
                            if significant:
                                self.last_significant_t = t
                            self.settled = False
                            self.tel.instant("screen.change", "observe", seq=frame.seq, tiles=n, sig=significant)
                            if self.on_change:
                                self.on_change(frame, significant)
                        else:
                            self.unchanged += 1
                if not self.settled and self.last_change_t and t - self.last_change_t >= self.settle_s:
                    self.settled = True
                    _, frame = self.slot.peek()
                    if frame is not None:
                        if self.preencode:
                            _, dt = frame.jpeg(*self.preencode)
                            if dt:
                                self.tel.instant("frame.preencode", "observe", seq=frame.seq, ms=dt * 1000)
                        self.tel.instant("screen.settled", "observe", seq=frame.seq)
                        if self.on_settle:
                            self.on_settle(frame)
                next_t += self.period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
        except BaseException as e:
            self.error = e
            self._ready.set()
            raise
        finally:
            src.close()

    def _mask(self, raw: np.ndarray) -> np.ndarray:
        if not raw.flags.writeable:
            raw = raw.copy()
        h, w = raw.shape[:2]
        for x0, y0, x1, y1 in self.masks:
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 > x0 and y1 > y0:
                raw[y0:y1, x0:x1] = self.mask_bgr
        return raw

    # helpers used from the asyncio side
    def quiet_for(self) -> float:
        return now() - self.last_change_t if self.last_change_t else float("inf")

    def stats(self) -> dict:
        return {
            "source": self.source_name,
            "captured": self.captured,
            "published": self.slot.published,
            "dropped_unconsumed": self.slot.dropped,
            "unchanged": self.unchanged,
        }


class OnDemandCapture:
    """What a sequential loop does: grab a fresh screenshot when it needs one."""

    def __init__(self, source: ScreenSource, detector: ChangeDetector | None = None):
        self.src = source
        self.det = detector or ChangeDetector()
        self._seq = 0
        self._last: np.ndarray | None = None

    def capture(self) -> Frame:
        raw = self.src.grab()
        if raw is None:  # DXGI: unchanged since the last grab
            raw = self._last
        assert raw is not None
        self._last = raw
        small = downscale_gray(raw)
        self._seq += 1
        return Frame(seq=self._seq, t=now(), bgr=raw, small=small, dirty=self.det.all_dirty(small), change_ratio=1.0)
