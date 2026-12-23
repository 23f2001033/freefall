"""Accessibility index via Windows UI Automation: element names and exact bounds, for free.

After the screen settles, a background thread snapshots the interactive elements of
the foreground window with one batched cross-process call (FindAllBuildCache). The
snapshot is used three ways:

1. Prompt hints: a compact "ELEMENTS" list lets the model answer `click #12`
   instead of regressing pixels. That means fewer output tokens and better grounding.
2. Execution-time re-resolution: `click #12` is resolved against the element's
   *live* bounding box right before dispatch, so a moved element is still hit (Q2).
3. Fast path: an unambiguous "click <name>" whose name matches exactly one element
   is executed without a model call.

The index costs zero inference credits (Q4). It never blocks: if UIA is slow or
empty (some custom-drawn apps), the agent falls back to pure vision.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..act.commands import Command
from ..core.telemetry import Telemetry, now
from ..hear.asr import normalize

# UIA control type ids
CT = {
    50000: "button", 50002: "checkbox", 50003: "combobox", 50004: "edit", 50005: "link", 50007: "listitem",
    50011: "menuitem", 50013: "radio", 50015: "slider", 50019: "tab", 50024: "treeitem", 50029: "dataitem",
    50031: "splitbutton", 50020: "text", 50006: "image",
}
INTERACTIVE = {k for k, v in CT.items() if v not in ("text", "image")}
UIA_BoundingRectanglePropertyId = 30001
UIA_ControlTypePropertyId = 30003
UIA_NamePropertyId = 30005
UIA_IsEnabledPropertyId = 30010
UIA_IsOffscreenPropertyId = 30022
TreeScope_Descendants = 4

_MODIFIERS = {
    "blue", "red", "green", "yellow", "orange", "purple", "pink", "gray", "grey", "black", "white", "dark", "light",
    "big", "large", "small", "the", "a", "an", "on", "button", "link", "tab", "icon", "option", "item", "menu", "please",
}
_RELATIONAL = re.compile(
    r"\b(next|below|above|under|beside|left|right|top|bottom|first|second|third|last|then|and|wait|no|not|instead|"
    r"other|after|before|near|again|all|every|each)\b"
)
_CLICK = re.compile(r"^(?:please )?(?:click|press|tap|hit|select|choose)(?: on)? (.+)$")


@dataclass
class Element:
    id: int
    name: str
    role: str
    rect: tuple[int, int, int, int]  # left, top, right, bottom (physical px)
    com: object = field(default=None, repr=False)

    @property
    def center(self) -> tuple[int, int]:
        left, top, right, bottom = self.rect
        return (left + right) // 2, (top + bottom) // 2


@dataclass
class IndexSnapshot:
    elements: list[Element]
    t: float
    build_ms: float
    window: str = ""

    def prompt_text(self, frame_w: int, frame_h: int, limit: int = 60) -> str:
        rows = []
        for e in self.elements[:limit]:
            cx, cy = e.center
            rows.append(f'#{e.id} {e.role} "{e.name[:40]}" [{round(cy / frame_h * 1000)}, {round(cx / frame_w * 1000)}]')
        return "\n".join(rows)


class UiaIndex:
    def __init__(self, tel: Telemetry, max_elements: int = 150, budget_ms: float = 600):
        self.tel = tel
        self.max_elements = max_elements
        self.budget_ms = budget_ms
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uia")
        self._snapshot: IndexSnapshot | None = None
        self._pending = threading.Event()
        self._uia = None
        self._cache = None
        self._cond = None
        self.available = False
        self.screen_changed_t = 0.0  # set by the agent: last significant screen change
        self._pool.submit(self._init).result(timeout=10)

    def _init(self) -> None:
        try:
            import comtypes
            import comtypes.client

            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as U

            self._U = U
            self._uia = comtypes.client.CreateObject(U.CUIAutomation, interface=U.IUIAutomation)
            cache = self._uia.CreateCacheRequest()
            for pid in (UIA_NamePropertyId, UIA_ControlTypePropertyId, UIA_BoundingRectanglePropertyId, UIA_IsEnabledPropertyId):
                cache.AddProperty(pid)
            self._cache = cache
            self._cond = self._uia.CreatePropertyCondition(UIA_IsOffscreenPropertyId, False)
            self.available = True
        except Exception as e:
            self.tel.instant("uia.unavailable", "observe", err=repr(e))

    # building
    def refresh_async(self) -> None:
        """Rebuild in the background (coalesced: at most one queued rebuild)."""
        if not self.available or self._pending.is_set():
            return
        self._pending.set()
        self._pool.submit(self._build)

    def _build(self) -> None:
        self._pending.clear()
        t0 = time.perf_counter()
        t_start = now()
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetForegroundWindow()
            root = self._uia.ElementFromHandle(hwnd)
            arr = root.FindAllBuildCache(TreeScope_Descendants, self._cond, self._cache)
            els: list[Element] = []
            n = arr.Length
            for i in range(n):
                el = arr.GetElement(i)
                ct = el.CachedControlType
                if ct not in CT:
                    continue
                name = (el.CachedName or "").strip()
                role = CT[ct]
                if not name and role != "edit":
                    continue
                if ct not in INTERACTIVE and len(name) > 40:
                    continue
                r = el.CachedBoundingRectangle
                rect = (r.left, r.top, r.right, r.bottom)
                if rect[2] - rect[0] < 4 or rect[3] - rect[1] < 4:
                    continue
                els.append(Element(id=len(els) + 1, name=name, role=role, rect=rect, com=el))
                if len(els) >= self.max_elements:
                    break
            # interactive first, then text
            els.sort(key=lambda e: (e.role in ("text", "image"), e.rect[1], e.rect[0]))
            for i, e in enumerate(els, 1):
                e.id = i
            ms = (time.perf_counter() - t0) * 1000
            title = ""
            try:
                title = root.CurrentName or ""
            except Exception:
                pass
            self._snapshot = IndexSnapshot(elements=els, t=t_start, build_ms=ms, window=title)
            self.tel.instant("uia.snapshot", "observe", n=len(els), scanned=n, ms=ms, window=title[:60])
        except Exception as e:
            self.tel.instant("uia.error", "observe", err=repr(e)[:200])

    def latest(self) -> IndexSnapshot | None:
        """Newest snapshot, or None if the screen changed significantly after it was taken."""
        s = self._snapshot
        if s is None or s.t < self.screen_changed_t:
            return None
        return s

    # execution-time resolution
    async def resolve(self, snapshot: IndexSnapshot, element_id: int) -> tuple[int, int] | None:
        if not 1 <= element_id <= len(snapshot.elements):
            return None
        el = snapshot.elements[element_id - 1]
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, self._live_center, el)

    def _live_center(self, el: Element) -> tuple[int, int] | None:
        try:
            if el.com.CurrentIsOffscreen:
                return None
            r = el.com.CurrentBoundingRectangle
            if r.right - r.left < 2:
                return None
            return (r.left + r.right) // 2, (r.top + r.bottom) // 2
        except Exception:
            return None

    # fast path
    def fast_match(self, instruction: str) -> Command | None:
        snap = self.latest()
        if snap is None:
            return None
        norm = normalize(instruction)
        m = _CLICK.match(norm)
        if not m or _RELATIONAL.search(norm):
            return None
        phrase = set(m.group(1).split())
        core = phrase - _MODIFIERS
        if not core:
            return None
        hits = []
        for e in snap.elements:
            if e.role in ("text", "image"):
                continue
            nn = normalize(e.name)
            name = set(nn.split())
            if name and name - _MODIFIERS and name <= phrase and core <= name:
                hits.append(e)
            elif nn.replace(" ", "") == "".join(w for w in m.group(1).split() if w not in _MODIFIERS):
                hits.append(e)  # ASR split a compound: "back up" -> Backup
        if len(hits) != 1:
            return None
        e = hits[0]
        return Command(op="click", raw=f"click #{e.id} {e.name}", element=e.id, label=e.name, screen_index=snap)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
