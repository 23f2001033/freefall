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
        c.configure(bg="#%02x%02x%02x" % (k[0] * 37 % 256, k[0] * 91 % 256, k[0] * 13 % 256))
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

    fa = Frame(1, 0, frame, small_a, np.zeros((1, 1), bool), 0)
    shifted = np.roll(frame, 110, axis=0)
    fb = Frame(2, 0, shifted, downscale_gray(shifted), np.zeros((1, 1), bool), 0)
    g = TargetGuard()
    res["guard_same"] = timeit(lambda: g.check(fa, Frame(3, 0, frame, small_a, np.zeros((1, 1), bool), 0), 960, 540))
    res["guard_relocate"] = timeit(lambda: g.check(fa, fb, 960, 540))

    from freefall.config import MODELS_DIR
    from freefall.hear.asr import Transcriber
    from freefall.hear.turn import SmartTurn
    from freefall.hear.vad import SileroVad
    from bench.tts import load, synth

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
