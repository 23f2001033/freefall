"""A captured screen frame plus the cheap derived data every loop needs."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(eq=False)
class Frame:
    seq: int  # monotonically increasing publish number
    t: float  # capture time (telemetry clock)
    bgr: np.ndarray  # full resolution, physical pixels, HxWx3 uint8
    small: np.ndarray  # 1/4-scale grayscale, used for diffing
    dirty: np.ndarray  # bool tile grid: which tiles changed vs. the previously published frame
    change_ratio: float  # fraction of tiles that changed
    _enc: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def width(self) -> int:
        return self.bgr.shape[1]

    @property
    def height(self) -> int:
        return self.bgr.shape[0]

    def jpeg(self, max_side: int = 1280, quality: int = 80) -> tuple[bytes, float]:
        """JPEG bytes (cached per setting) and the encode time in seconds (0 when cached).

        The lock makes a second caller wait for the first encode instead of doing it twice.
        That is what lets the observer pre-encode on settle while inference reuses the bytes.
        """
        key = (max_side, quality)
        with self._lock:
            hit = self._enc.get(key)
            if hit is not None:
                return hit, 0.0
            import time

            t0 = time.perf_counter()
            h, w = self.bgr.shape[:2]
            s = min(1.0, max_side / max(w, h))
            img = self.bgr if s >= 1.0 else cv2.resize(self.bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError("jpeg encode failed")
            data = buf.tobytes()
            self._enc[key] = data
            return data, time.perf_counter() - t0

    def has_jpeg(self, max_side: int = 1280, quality: int = 80) -> bool:
        return (max_side, quality) in self._enc

    def gray_crop(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        h, w = self.bgr.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        return cv2.cvtColor(self.bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
