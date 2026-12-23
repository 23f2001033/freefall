"""Execution-time target verification (Q2: the UI changed while the model was generating).

Each pointer command remembers the exact frame the model looked at. Right before
dispatch we compare the patch around the target in that frame with the same patch
in the newest frame:

* unchanged                        -> click as planned
* changed, but the patch is found  -> the target moved (scroll, layout shift,
  nearby in the newest frame          banner pushed it down): click where it is now,
                                      a few ms (coarse-to-fine match), no extra model call
* changed and not found, or        -> stale: drop the command and replan on a
  ambiguous (two equally good spots)  fresh frame

The search runs on grayscale, which cannot tell two same-label buttons of different
colours apart. When it finds two equally good spots, colour decides between them, and
only a clear colour difference counts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..perception.frame import Frame


@dataclass
class GuardResult:
    verdict: str  # same | relocated | stale
    x: int
    y: int
    score: float = 0.0
    mad: float = 0.0
    ms: float = 0.0
    reason: str = ""


class TargetGuard:
    def __init__(
        self,
        half_w: int = 56,
        half_h: int = 28,
        same_mad: float = 6.0,
        search: int = 320,
        match_thresh: float = 0.86,
        ambiguity_margin: float = 0.04,
        min_texture: float = 6.0,
        relocalize: bool = True,
    ):
        self.half_w, self.half_h = half_w, half_h
        self.same_mad = same_mad
        self.search = search
        self.match_thresh = match_thresh
        self.ambiguity_margin = ambiguity_margin
        self.min_texture = min_texture
        self.relocalize = relocalize

    def check(self, planned: Frame, latest: Frame, x: int, y: int) -> GuardResult:
        t0 = time.perf_counter()
        if latest is planned or latest.seq == planned.seq:
            return GuardResult("same", x, y, ms=0.0, reason="same frame")
        x0, y0, x1, y1 = x - self.half_w, y - self.half_h, x + self.half_w, y + self.half_h
        old = planned.gray_crop(x0, y0, x1, y1)
        new = latest.gray_crop(x0, y0, x1, y1)
        if old.shape != new.shape or old.size == 0:
            return GuardResult("stale", x, y, reason="patch out of bounds", ms=_ms(t0))
        mad = float(cv2.absdiff(old, new).mean())
        if mad <= self.same_mad:
            return GuardResult("same", x, y, mad=mad, ms=_ms(t0))
        if not self.relocalize:
            return GuardResult("stale", x, y, mad=mad, reason="target region changed", ms=_ms(t0))
        if float(old.std()) < self.min_texture:
            return GuardResult("stale", x, y, mad=mad, reason="patch too flat to track", ms=_ms(t0))
        # Where is the old patch now? Search a window around the original point.
        cx0 = max(0, x0) - self.search
        cy0 = max(0, y0) - self.search
        wx0, wy0 = max(0, cx0), max(0, cy0)
        win = latest.gray_crop(wx0, wy0, max(0, x0) + old.shape[1] + self.search, max(0, y0) + old.shape[0] + self.search)
        if win.shape[0] < old.shape[0] or win.shape[1] < old.shape[1]:
            return GuardResult("stale", x, y, mad=mad, reason="search window too small", ms=_ms(t0))
        found = self._locate(win, old)
        if found is None:
            return GuardResult("stale", x, y, mad=mad, reason="target not found", ms=_ms(t0))
        (lx, ly), best, second, other = found
        if best < self.match_thresh:
            return GuardResult("stale", x, y, score=best, mad=mad, reason="target not found", ms=_ms(t0))
        px0, py0 = max(0, x0), max(0, y0)
        reason = ""
        if second >= best - self.ambiguity_margin:
            # Same shape twice (e.g. two "Export" buttons). Normalized grayscale correlation
            # ignores fill colour, so let colour decide; if it cannot, never guess.
            ph, pw = old.shape
            ref = _bgr_crop(planned, px0, py0, pw, ph)
            ma = _bgr_mad(ref, _bgr_crop(latest, wx0 + lx, wy0 + ly, pw, ph))
            mb = _bgr_mad(ref, _bgr_crop(latest, wx0 + other[0], wy0 + other[1], pw, ph))
            if mb < ma:
                (lx, ly), ma, mb = other, mb, ma
            if not (ma <= 2 * self.same_mad and mb >= ma + 2 * self.same_mad):
                return GuardResult("stale", x, y, score=best, mad=mad, reason="ambiguous match", ms=_ms(t0))
            reason = "colour tie-break"
        # Offset of the click point inside the patch is preserved.
        nx = wx0 + lx + (x - px0)
        ny = wy0 + ly + (y - py0)
        return GuardResult("relocated", int(nx), int(ny), score=best, mad=mad, ms=_ms(t0), reason=reason)


    def _locate(self, win: np.ndarray, tpl: np.ndarray) -> tuple[tuple[int, int], float, float, tuple[int, int]] | None:
        """Best match of `tpl` in `win`: ((x, y), best score, best score elsewhere, where that is).

        Coarse to fine: correlate at half resolution (16x fewer multiply-adds), keep
        the best peak and the best peak outside it, then re-score both at full
        resolution within +-3 px. Both the threshold and the ambiguity test use full
        resolution scores, as an exhaustive full resolution search would.
        """
        ph, pw = tpl.shape
        win2 = cv2.resize(win, (win.shape[1] // 2, win.shape[0] // 2), interpolation=cv2.INTER_AREA)
        tpl2 = cv2.resize(tpl, (pw // 2, ph // 2), interpolation=cv2.INTER_AREA)
        if win2.shape[0] < tpl2.shape[0] or win2.shape[1] < tpl2.shape[1]:
            return None
        res = cv2.matchTemplate(win2, tpl2, cv2.TM_CCOEFF_NORMED)
        _, _, _, loc1 = cv2.minMaxLoc(res)
        h2, w2 = tpl2.shape
        res[max(0, loc1[1] - h2 // 2) : loc1[1] + h2 // 2 + 1, max(0, loc1[0] - w2 // 2) : loc1[0] + w2 // 2 + 1] = -1.0
        _, c2, _, loc2 = cv2.minMaxLoc(res)
        cands = [loc1] + ([loc2] if c2 > -1.0 else [])
        scored = []
        r = 3
        for cx, cy in cands:
            fx, fy = 2 * cx, 2 * cy
            x0, y0 = max(0, fx - r), max(0, fy - r)
            x1, y1 = min(win.shape[1], fx + r + pw + 1), min(win.shape[0], fy + r + ph + 1)
            sub = win[y0:y1, x0:x1]
            if sub.shape[0] < ph or sub.shape[1] < pw:
                continue
            fine = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
            _, sc, _, (lx, ly) = cv2.minMaxLoc(fine)
            scored.append((float(sc), (x0 + lx, y0 + ly)))
        if not scored:
            return None
        best, loc = scored[0]
        distinct = len(scored) > 1 and abs(scored[1][1][0] - loc[0]) + abs(scored[1][1][1] - loc[1]) > 2
        second, other = (scored[1][0], scored[1][1]) if distinct else (-1.0, loc)
        if distinct and second > best:  # the runner-up re-scored higher at full resolution
            best, second, loc, other = second, best, other, loc
        return loc, best, second, other


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def _bgr_crop(frame: Frame, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    return frame.bgr[max(0, y0) : max(0, y0) + h, max(0, x0) : max(0, x0) + w]


def _bgr_mad(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference over all three channels; inf when the crops differ in size (frame edge)."""
    return float(cv2.absdiff(a, b).mean()) if a.shape == b.shape and a.size else float("inf")


def region_changed(planned: Frame, latest: Frame, x0: int, y0: int, x1: int, y1: int, thresh: float = 6.0) -> bool:
    a = planned.gray_crop(x0, y0, x1, y1)
    b = latest.gray_crop(x0, y0, x1, y1)
    if a.shape != b.shape or a.size == 0:
        return True
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) > thresh
