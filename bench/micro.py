"""Per-stage cost micro-benchmarks on this machine (no model calls).

    python -m bench.micro

Measures what each pipeline stage costs, for the traditional loop and for Freefall:
screenshot (GDI vs DXGI), change detection, image encode (PNG vs JPEG, on the
critical path vs pre-encoded), guard check, VAD window, Smart Turn, ASR final
decode, and SendInput dispatch.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from freefall.core.win import make_dpi_aware

OUT = Path(__file__).resolve().parent / "results" / "micro.json"


def arena_scene() -> np.ndarray:
    """1080p scene of labeled, colored buttons (like bench/arena), BGR."""
    img = np.full((1080, 1920, 3), (249, 246, 244), np.uint8)
    img[:100] = (55, 41, 31)
    labels = ["Export", "Archive", "Refresh", "Invoice", "Reports", "Upload", "Share", "Delete", "Merge", "Filter",
              "Print", "Publish", "Preview", "Backup", "Rename", "Schedule", "Approve", "Download", "Compare", "Invite"]
    colors = [(235, 99, 37), (38, 38, 220), (74, 163, 22), (12, 88, 234), (237, 58, 124), (99, 85, 75), (136, 148, 13), (119, 39, 219)]
    for i, lab in enumerate(labels):
        cx, cy = 200 + (i % 5) * 380, 220 + (i // 5) * 220
        if i == 12:
            cx, cy = 960, 560
        cv2.rectangle(img, (cx - 150, cy - 46), (cx + 150, cy + 46), colors[i % len(colors)], -1)
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_DUPLEX, 1.3, 2)
        cv2.putText(img, lab, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def timeit(fn, n=30, warm=3) -> dict:
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(statistics.median(ts), 3), "p90_ms": round(float(np.percentile(ts, 90)), 3), "n": n}


def animated_window(stop: threading.Event) -> None:
    """A tiny window that repaints every frame, so DXGI always has a new frame to deliver."""
    import gc

    try:
        _animated_window(stop)
    finally:
        gc.collect()  # free Tk objects on this thread, or Tcl aborts at exit ("deleted by the wrong thread")


def _animated_window(stop: threading.Event) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry("40x40+0+0")
    c = tk.Canvas(root, width=40, height=40, highlightthickness=0)
    c.pack()
    k = [0]

    def tick():
        if stop.is_set():
            root.destroy()
            return
        k[0] += 1
        c.configure(bg=f"#{k[0] * 37 % 256:02x}{k[0] * 91 % 256:02x}{k[0] * 13 % 256:02x}")
        root.after(8, tick)

    tick()
    root.mainloop()


def main() -> None:
    make_dpi_aware()
    res: dict[str, dict] = {}
    from freefall.perception.capture import DxgiSource, MssSource

    gdi = MssSource()
    res["capture_gdi_mss"] = timeit(gdi.grab, n=20)
    frame = gdi.grab()

    stop = threading.Event()
    th = threading.Thread(target=animated_window, args=(stop,), daemon=True)
    th.start()
    time.sleep(0.8)
    dx = DxgiSource()
    ts = []
    t_end = time.perf_counter() + 3
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        f = dx.grab()
        if f is not None:
            ts.append((time.perf_counter() - t0) * 1000)
        time.sleep(0.004)
    res["capture_dxgi_new_frame"] = {"p50_ms": round(statistics.median(ts), 3), "p90_ms": round(float(np.percentile(ts, 90)), 3), "n": len(ts)}
    t0 = time.perf_counter()
    n_none = 0
    for _ in range(200):
        if dx.grab() is None:
            n_none += 1
    stop.set()
    dx.close()

    from freefall.perception.change import ChangeDetector, downscale_gray

    det = ChangeDetector()
    small_a = downscale_gray(frame)
    b = frame.copy()
    cv2.putText(b, "changed", (900, 500), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
    res["downscale_gray_1080p"] = timeit(lambda: downscale_gray(b))
    small_b = downscale_gray(b)
    res["tile_diff"] = timeit(lambda: det.compare(small_a, small_b))

    h, w = frame.shape[:2]
    small = cv2.resize(frame, (1280, round(1280 * h / w)), interpolation=cv2.INTER_AREA)
    res["png_encode_full_res"] = timeit(lambda: cv2.imencode(".png", frame), n=10)
    res["jpeg_encode_1280_q80"] = timeit(lambda: cv2.imencode(".jpg", cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80]))
    res["jpeg_bytes_kb"] = {"value": len(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]) // 1024}

    from freefall.act.guard import TargetGuard
    from freefall.perception.frame import Frame

    # The guard needs texture to track: use a deterministic arena-like scene (labeled buttons),
    # not whatever happens to be on the desktop (a flat desktop makes the guard return early).
    scene = arena_scene()
    sa = downscale_gray(scene)
    fa = Frame(1, 0, scene, sa, np.zeros((1, 1), bool), 0)
    shifted = np.vstack([np.full((110, scene.shape[1], 3), (199, 243, 254), np.uint8), scene[:-110]])  # notification bar
    fb = Frame(2, 0, shifted, downscale_gray(shifted), np.zeros((1, 1), bool), 0)
    gone = scene.copy()
    gone[500:620, 800:1120] = (249, 246, 244)
    fc = Frame(4, 0, gone, downscale_gray(gone), np.zeros((1, 1), bool), 0)
    g = TargetGuard()
    tx, ty = 960, 560  # center of a button
    assert g.check(fa, fb, tx, ty).verdict == "relocated", g.check(fa, fb, tx, ty)
    assert g.check(fa, fc, tx, ty).verdict == "stale"
    res["guard_same"] = timeit(lambda: g.check(fa, Frame(3, 0, scene.copy(), sa, np.zeros((1, 1), bool), 0), tx, ty))
    res["guard_relocate"] = timeit(lambda: g.check(fa, fb, tx, ty))
    res["guard_stale"] = timeit(lambda: g.check(fa, fc, tx, ty))

    from bench.tts import load, synth
    from freefall.config import MODELS_DIR
    from freefall.hear.asr import Transcriber
    from freefall.hear.turn import SmartTurn
    from freefall.hear.vad import SileroVad

    audio = load(synth("click the blue export button"))
    vad = SileroVad(str(MODELS_DIR / "silero_vad_v5.onnx"))
    win = np.zeros(512, np.float32)
    res["vad_32ms_window"] = timeit(lambda: vad.process(win), n=200)
    st = SmartTurn(str(MODELS_DIR / "smart-turn-v3.2-cpu.onnx"))
    res["smart_turn_check"] = timeit(lambda: st.probability(audio))
    asr = Transcriber()
    res["asr_final_decode_2s"] = timeit(lambda: asr.transcribe(audio), n=10)

    from freefall.act import winput

    pos = winput.cursor_pos()
    res["sendinput_move"] = timeit(lambda: winput.move(*pos), n=50)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
