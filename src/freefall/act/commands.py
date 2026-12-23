"""The command language the model speaks, one command per line.

    click [y, x] Save          left click (Gemini point convention: [y, x], 0-1000 normalized)
    dclick [y, x] label        double click
    rclick [y, x] label        right click
    click #12 Save             click element 12 from the accessibility index
    type hello world           type text into the focused control ("\\n" = Enter)
    key ctrl+s                 key chord
    scroll down 5 [y, x]       scroll n notches (optionally at a point)
    wait                       stop; the screen will change; replan after it settles
    watch [y0, x0, y1, x1]     stop; replan only when this region changes
    done                       instruction satisfied
    say text                   short message for the user

The format is compact (few output tokens), and a newline means the command is
complete, so a streamed reply can be executed line by line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..perception.frame import Frame

POINTER_OPS = {"click", "dclick", "rclick"}
SCREEN_CHANGING_OPS = {"click", "dclick", "rclick", "key", "scroll"}


@dataclass(eq=False)
class Command:
    op: str
    raw: str
    y: float | None = None  # normalized 0-1000
    x: float | None = None
    element: int | None = None
    label: str = ""
    text: str = ""
    keys: str = ""
    amount: int = 0
    region: tuple[float, float, float, float] | None = None  # y0, x0, y1, x1 normalized
    # provenance, filled in by the thinker
    task: Any = None
    call_id: int = 0
    index_in_call: int = 0
    frame: Frame | None = None
    screen_index: Any = None
    t_parsed: float = 0.0
    source: str = "model"  # model | fast_path
    meta: dict = field(default_factory=dict)

    @property
    def is_pointer(self) -> bool:
        return self.op in POINTER_OPS

    @property
    def changes_screen(self) -> bool:
        return self.op in SCREEN_CHANGING_OPS or (self.op == "type" and "\n" in self.text)

    def target_px(self, width: int, height: int) -> tuple[int, int] | None:
        if self.x is None or self.y is None:
            return None
        return round(self.x / 1000 * (width - 1)), round(self.y / 1000 * (height - 1))

    def __str__(self) -> str:
        return self.raw


_NUM = r"(-?\d+(?:\.\d+)?)"
_POINT = rf"\[\s*{_NUM}\s*,\s*{_NUM}\s*\]"
_BOX = rf"\[\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\]"
RE_POINTER = re.compile(rf"^(click|dclick|rclick|double_click|right_click)\s*{_POINT}\s*(.*)$", re.I)
# The model sometimes answers with its native box format, [ymin, xmin, ymax, xmax]: click the centre.
RE_POINTER_BOX = re.compile(rf"^(click|dclick|rclick|double_click|right_click)\s*{_BOX}\s*(.*)$", re.I)
RE_ELEMENT = re.compile(r"^(click|dclick|rclick|double_click|right_click)\s*#(\d+)\s*(.*)$", re.I)
RE_SCROLL = re.compile(rf"^scroll\s+(up|down)\s*(\d+)?\s*(?:{_POINT})?\s*$", re.I)
RE_WATCH = re.compile(rf"^watch\s*(?:{_BOX})?\s*$", re.I)
_OP_ALIASES = {"double_click": "dclick", "right_click": "rclick"}


def _clamp(v: float) -> float:
    return max(0.0, min(1000.0, v))


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'`":
        s = s[1:-1]
    return s


def parse_line(line: str) -> Command | None:
    """Parse one line. Returns None for blank, prose or invalid lines (they are ignored, never guessed)."""
    raw = line.strip().strip("`").strip()
    if not raw or raw.startswith(("#", "//")):
        return None
    if raw.startswith("- "):
        raw = raw[2:].strip()
    low = raw.lower()
    m = RE_POINTER.match(raw)
    if m:
        op = _OP_ALIASES.get(m.group(1).lower(), m.group(1).lower())
        y, x = _clamp(float(m.group(2))), _clamp(float(m.group(3)))
        return Command(op=op, raw=raw, y=y, x=x, label=_unquote(m.group(4)))
    m = RE_POINTER_BOX.match(raw)
    if m:
        op = _OP_ALIASES.get(m.group(1).lower(), m.group(1).lower())
        y0, x0, y1, x1 = (_clamp(float(g)) for g in m.groups()[1:5])
        return Command(op=op, raw=raw, y=(y0 + y1) / 2, x=(x0 + x1) / 2, label=_unquote(m.group(6)))
    m = RE_ELEMENT.match(raw)
    if m:
        op = _OP_ALIASES.get(m.group(1).lower(), m.group(1).lower())
        return Command(op=op, raw=raw, element=int(m.group(2)), label=_unquote(m.group(3)))
    if low.startswith("type ") or low == "type":
        text = _unquote(raw[5:])
        text = text.replace("\\n", "\n").replace("\\t", "\t")
        return Command(op="type", raw=raw, text=text) if text else None
    if low.startswith("key "):
        keys = raw[4:].strip().lower().replace(" ", "")
        return Command(op="key", raw=raw, keys=keys) if keys else None
    m = RE_SCROLL.match(raw)
    if m:
        amount = int(m.group(2) or 3) * (1 if m.group(1).lower() == "up" else -1)
        cmd = Command(op="scroll", raw=raw, amount=amount)
        if m.group(3) is not None:
            cmd.y, cmd.x = _clamp(float(m.group(3))), _clamp(float(m.group(4)))
        return cmd
    m = RE_WATCH.match(raw)
    if m:
        region = None
        if m.group(1) is not None:
            region = tuple(_clamp(float(g)) for g in m.groups())  # type: ignore[assignment]
        return Command(op="watch", raw=raw, region=region)
    if low in ("wait", "wait()"):
        return Command(op="wait", raw=raw)
    if low in ("done", "done()", "done."):
        return Command(op="done", raw=raw)
    if low.startswith("say "):
        return Command(op="say", raw=raw, text=_unquote(raw[4:]))
    return None


class LineParser:
    """Incremental parser: feed streamed text deltas, get commands as soon as each line is complete."""

    def __init__(self) -> None:
        self._buf = ""
        self.lines_seen = 0
        self.rejected: list[str] = []

    def feed(self, delta: str) -> list[Command]:
        self._buf += delta
        out: list[Command] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._take(line, out)
        return out

    def flush(self) -> list[Command]:
        out: list[Command] = []
        if self._buf.strip():
            self._take(self._buf, out)
        self._buf = ""
        return out

    def _take(self, line: str, out: list[Command]) -> None:
        if not line.strip() or line.strip().startswith("```"):
            return
        self.lines_seen += 1
        cmd = parse_line(line)
        if cmd is None:
            self.rejected.append(line)
        else:
            out.append(cmd)
