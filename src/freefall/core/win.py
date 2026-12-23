"""Small Win32 helpers (no-ops elsewhere)."""

from __future__ import annotations

import ctypes
import sys

IS_WIN = sys.platform == "win32"


def make_dpi_aware() -> None:
    """Per-monitor DPI awareness v2. Capture and input then share physical pixels.

    Without this, on a 125%-scaled display, DXGI returns 1920x1080 frames while
    the input APIs expect 1536x864 logical coordinates, and every click lands off-target.
    """
    if not IS_WIN:
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def screen_size() -> tuple[int, int]:
    if not IS_WIN:
        return (1920, 1080)
    u = ctypes.windll.user32
    return u.GetSystemMetrics(0), u.GetSystemMetrics(1)


def exclude_from_capture(hwnd: int) -> bool:
    """Hide a window we own from screen capture (WDA_EXCLUDEFROMCAPTURE, Win10 2004+).

    The user still sees it, but DXGI/WGC frames do not contain it, so the agent
    never sees (or clicks on) its own HUD.
    """
    if not IS_WIN:
        return False
    WDA_EXCLUDEFROMCAPTURE = 0x11
    return bool(ctypes.windll.user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), WDA_EXCLUDEFROMCAPTURE))


def foreground_window_title() -> str:
    if not IS_WIN:
        return ""
    u = ctypes.windll.user32
    hwnd = u.GetForegroundWindow()
    n = u.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    u.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def key_down(vk: int) -> bool:
    if not IS_WIN:
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
