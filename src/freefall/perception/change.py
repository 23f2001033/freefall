"""Tile-grid change detection.

Diffing happens on a 1/4-scale grayscale copy (480x270 for a 1080p screen) and is
aggregated into 16x16 tiles (64x64 px at full resolution). It costs well under
1 ms and answers *where* the screen changed, not just whether it did. Several
decisions use that answer:

* publish a new frame only when a tile changed (an unchanged screen costs nothing)
* "significant" changes (>= N tiles) wake the model; a blinking caret does not
* stale-click checks and watch regions only look at the tiles they care about
"""

from __future__ import annotations

import cv2
import numpy as np

SCALE = 4


def downscale_gray(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class ChangeDetector:
    def __init__(self, tile: int = 16, pixel_thresh: int = 18, tile_frac: float = 0.01):
        self.tile = tile
        self.pixel_thresh = pixel_thresh
        self.tile_frac = tile_frac

    def grid_shape(self, small: np.ndarray) -> tuple[int, int]:
        h, w = small.shape[:2]
        return -(-h // self.tile), -(-w // self.tile)

    def compare(self, ref: np.ndarray, cur: np.ndarray) -> np.ndarray:
        """Bool grid (rows, cols): True where a tile changed meaningfully."""
        diff = cv2.absdiff(ref, cur)
        mask = (diff > self.pixel_thresh).astype(np.float32)
        t = self.tile
        h, w = mask.shape
        rows, cols = -(-h // t), -(-w // t)
        pad_h, pad_w = rows * t - h, cols * t - w
        if pad_h or pad_w:
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)))
        frac = mask.reshape(rows, t, cols, t).mean(axis=(1, 3))
        return frac > self.tile_frac

    def all_dirty(self, small: np.ndarray) -> np.ndarray:
        return np.ones(self.grid_shape(small), dtype=bool)


def tiles_for_rect(grid: np.ndarray, frame_w: int, frame_h: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Slice of the tile grid covering a full-resolution pixel rectangle."""
    rows, cols = grid.shape
    tw, th = frame_w / cols, frame_h / rows
    c0, c1 = max(0, int(x0 // tw)), min(cols, int(-(-x1 // tw)))
    r0, r1 = max(0, int(y0 // th)), min(rows, int(-(-y1 // th)))
    return grid[r0:r1, c0:c1]
