"""Screen sources.

DXGI Desktop Duplication (via dxcam) is the default: the GPU copies the desktop
image, and `grab()` returns None when nothing changed since the last call, so
change detection starts in the OS. On this laptop a GDI grab (mss) costs about
88 ms per 1080p frame; DXGI costs a few.
"""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np


class ScreenSource(Protocol):
    name: str

    def grab(self) -> np.ndarray | None:
        """Newest BGR frame, or None if the screen has not changed since the last grab."""
        ...

    def close(self) -> None: ...


def _import_dxcam():
    """Import dxcam, skipping graphics adapters that cannot create a D3D11 device.

    dxcam opens every adapter at import. On a hybrid-GPU laptop a crashed or powered-down
    discrete GPU ("GPU is lost") makes that fail, although the display (on the integrated
    GPU) can be captured fine. Retry the import with only the adapters that work.
    """
    import sys

    try:
        import dxcam

        return dxcam
    except ValueError:
        io, dev = sys.modules.get("dxcam.util.io"), sys.modules.get("dxcam.dxcam")
        if io is None or dev is None:
            raise
        scan = io.enum_dxgi_adapters

        def usable_adapters():
            ok = []
            for a in scan():
                try:
                    dev.Device(a)
                    ok.append(a)
                except Exception:
                    pass
            return ok

        io.enum_dxgi_adapters = usable_adapters
        sys.modules.pop("dxcam", None)
        import dxcam

        print(f"[capture] skipped unusable graphics adapter(s); capturing on {len(dxcam.device_info().splitlines())} usable")
        return dxcam


class DxgiSource:
    name = "dxgi"

    def __init__(self, output_idx: int = 0, device_idx: int = 0):
        dxcam = _import_dxcam()

        self._cam = dxcam.create(device_idx=device_idx, output_idx=output_idx, output_color="BGR", max_buffer_len=2)
        # The first grab after creation can return None until DXGI has a frame.
        deadline = time.perf_counter() + 1.0
        self._first: np.ndarray | None = None
        while self._first is None and time.perf_counter() < deadline:
            self._first = self._cam.grab()
            if self._first is None:
                time.sleep(0.01)

    def grab(self) -> np.ndarray | None:
        if self._first is not None:
            f, self._first = self._first, None
            return f
        return self._cam.grab()

    def close(self) -> None:
        try:
            self._cam.release()
        except Exception:
            pass


class MssSource:
    """GDI BitBlt fallback (and what the traditional loop uses for its screenshots)."""

    name = "gdi"

    def __init__(self, monitor: int = 1):
        import mss

        self._sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        self._mon = self._sct.monitors[monitor]

    def grab(self) -> np.ndarray | None:
        img = np.asarray(self._sct.grab(self._mon))
        return np.ascontiguousarray(img[:, :, :3])

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass


def open_screen_source(prefer: str = "dxgi") -> ScreenSource:
    if prefer == "dxgi":
        try:
            return DxgiSource()
        except Exception as e:  # e.g. DXGI_ERROR_UNSUPPORTED on some hybrid-GPU setups
            print(f"[capture] DXGI unavailable ({e!r}); falling back to GDI")
    return MssSource()
