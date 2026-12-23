"""Direct Win32 SendInput: no artificial pauses, Unicode typing, DPI-correct.

pyautogui sleeps 100 ms after every call by default and uses legacy mouse_event.
Here one SendInput call carries a whole click (move + down + up) or a whole
string of Unicode key events, so dispatch costs well under a millisecond.
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes

IS_WIN = sys.platform == "win32"

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x0001, 0x0002, 0x0004
WHEEL_DELTA = 120

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _U(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


VK = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D, "shift": 0x10, "ctrl": 0x11, "control": 0x11,
    "alt": 0x12, "pause": 0x13, "capslock": 0x14, "esc": 0x1B, "escape": 0x1B, "space": 0x20, "pageup": 0x21,
    "pagedown": 0x22, "end": 0x23, "home": 0x24, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "printscreen": 0x2C, "insert": 0x2D, "delete": 0x2E, "del": 0x2E, "win": 0x5B, "lwin": 0x5B, "windows": 0x5B,
    "apps": 0x5D, "menu": 0x5D,
}
VK.update({f"f{i}": 0x6F + i for i in range(1, 25)})
VK.update({chr(c): c for c in range(ord("0"), ord("9") + 1)})
VK.update({chr(c).lower(): c for c in range(ord("A"), ord("Z") + 1)})
VK.update({"plus": 0xBB, "=": 0xBB, "minus": 0xBD, "-": 0xBD, ",": 0xBC, ".": 0xBE, "/": 0xBF, ";": 0xBA})
EXTENDED = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5D}


def _send(inputs: list[INPUT]) -> int:
    if not IS_WIN or not inputs:
        return 0
    arr = (INPUT * len(inputs))(*inputs)
    return ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))


def _virtual_desktop() -> tuple[int, int, int, int]:
    u = ctypes.windll.user32
    return u.GetSystemMetrics(76), u.GetSystemMetrics(77), u.GetSystemMetrics(78), u.GetSystemMetrics(79)


def _mouse(flags: int, x: int | None = None, y: int | None = None, data: int = 0) -> INPUT:
    inp = INPUT(type=INPUT_MOUSE)
    if x is not None and y is not None:
        vx, vy, vw, vh = _virtual_desktop()
        inp.mi.dx = int(round((x - vx) * 65535 / max(1, vw - 1)))
        inp.mi.dy = int(round((y - vy) * 65535 / max(1, vh - 1)))
        flags |= MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    inp.mi.dwFlags = flags
    inp.mi.mouseData = ctypes.c_uint32(data).value
    return inp


def _key(vk: int = 0, scan: int = 0, up: bool = False, unicode: bool = False) -> INPUT:
    inp = INPUT(type=INPUT_KEYBOARD)
    flags = KEYEVENTF_KEYUP if up else 0
    if unicode:
        flags |= KEYEVENTF_UNICODE
        inp.ki.wScan = scan
    else:
        inp.ki.wVk = vk
        if vk in EXTENDED:
            flags |= KEYEVENTF_EXTENDEDKEY
    inp.ki.dwFlags = flags
    return inp


def move(x: int, y: int) -> None:
    _send([_mouse(0, x, y)])


def click(x: int, y: int, button: str = "left", double: bool = False) -> None:
    down, up = (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP) if button == "left" else (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)
    seq = [_mouse(0, x, y), _mouse(down), _mouse(up)]
    _send(seq)
    if double:
        time.sleep(0.03)
        _send([_mouse(down), _mouse(up)])


def scroll(amount: int, x: int | None = None, y: int | None = None) -> None:
    seq = []
    if x is not None and y is not None:
        seq.append(_mouse(0, x, y))
    seq.append(_mouse(MOUSEEVENTF_WHEEL, data=amount * WHEEL_DELTA))
    _send(seq)


def type_text(text: str) -> None:
    """Type arbitrary Unicode text. '\\n' presses Enter, '\\t' presses Tab."""
    seq: list[INPUT] = []
    for ch in text:
        if ch == "\n":
            seq += [_key(VK["enter"]), _key(VK["enter"], up=True)]
        elif ch == "\t":
            seq += [_key(VK["tab"]), _key(VK["tab"], up=True)]
        else:
            data = ch.encode("utf-16-le")
            for i in range(0, len(data), 2):
                unit = int.from_bytes(data[i : i + 2], "little")
                seq += [_key(scan=unit, unicode=True), _key(scan=unit, up=True, unicode=True)]
    # Chunk so very long strings don't overflow the input queue of slow apps.
    for i in range(0, len(seq), 200):
        _send(seq[i : i + 200])


def key_combo(combo: str) -> None:
    """Press a chord like 'ctrl+shift+s', 'enter', 'alt+f4'."""
    parts = [p for p in combo.lower().replace(" ", "").split("+") if p]
    vks = []
    for p in parts:
        if p not in VK:
            raise ValueError(f"unknown key {p!r}")
        vks.append(VK[p])
    seq = [_key(v) for v in vks] + [_key(v, up=True) for v in reversed(vks)]
    _send(seq)


def cursor_pos() -> tuple[int, int]:
    if not IS_WIN:
        return (0, 0)
    pt = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y
