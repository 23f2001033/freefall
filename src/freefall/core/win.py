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


def make_overlay(hwnd: int) -> bool:
    """Click-through, never-activated, not in Alt+Tab: input aimed at what lies
    under the overlay reaches that window, and the overlay never steals focus."""
    if not IS_WIN:
        return False
    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT, WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x20, 0x80000, 0x80, 0x08000000
    u = ctypes.windll.user32
    u.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    u.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
    u.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    u.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
    style = u.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    u.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
    return True


def window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) in physical pixels (the process is DPI aware)."""
    if not IS_WIN:
        return None
    r = (ctypes.c_long * 4)()
    if not ctypes.windll.user32.GetWindowRect(ctypes.c_void_p(hwnd), r):
        return None
    return r[0], r[1], r[2], r[3]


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


def find_window(title_substr: str) -> int:
    """First visible top-level window whose title contains `title_substr` (0 if none)."""
    if not IS_WIN:
        return 0
    u = ctypes.windll.user32
    found = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def cb(hwnd, _):
        if u.IsWindowVisible(hwnd):
            n = u.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                u.GetWindowTextW(hwnd, buf, n + 1)
                if title_substr.lower() in buf.value.lower():
                    found.append(hwnd)
                    return False
        return True

    u.EnumWindows(WNDENUMPROC(cb), 0)
    return found[0] if found else 0


def bring_to_front(hwnd: int) -> bool:
    """Foreground a window despite focus-stealing prevention (the documented Alt-key trick)."""
    if not IS_WIN or not hwnd:
        return False
    u = ctypes.windll.user32
    u.ShowWindow(ctypes.c_void_p(hwnd), 9)  # SW_RESTORE
    u.keybd_event(0x12, 0, 0, 0)  # Alt down
    ok = bool(u.SetForegroundWindow(ctypes.c_void_p(hwnd)))
    u.keybd_event(0x12, 0, 2, 0)  # Alt up
    return ok
