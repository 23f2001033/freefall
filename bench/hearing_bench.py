"""End-of-turn benchmark: last spoken word -> committed transcript.

Plays synthesized utterances through the real hearing pipeline (virtual mic ->
Silero VAD -> Parakeet ASR -> end-of-turn) and compares Smart Turn endpointing
with fixed-silence endpointing. Mid-sentence pauses ("click the… [600 ms] …red
button") check that faster endpointing doesn't cut users off.

    python -m bench.hearing_bench [--repeats 3]
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import time
from pathlib import Path

import numpy as np

from bench.tts import load, synth
from freefall.config import Config
from freefall.core.telemetry import Telemetry
from freefall.hear.asr import normalize
from freefall.hear.hearing import Hearing
from freefall.hear.sources import VirtualMic, speech_end_index

OUT = Path(__file__).resolve().parent / "results"

# (segments, expected final text). Segments are joined with the given silence (ms).
UTTERANCES = [
    (["click the blue export button"], "click the blue export button"),
    (["open settings"], "open settings"),
    (["search for wireless headphones"], "search for wireless headphones"),
    (["close the popup"], "close the popup"),
    (["click the red button, no wait, the green one"], "click the red button no wait the green one"),
    (["type hello world and press enter"], "type hello world and press enter"),
    (["click the [pause 600] archive button"], "click the archive button"),
    (["open the [pause 700] reports tab"], "open the reports tab"),
    (["select the third item in the list"], "select the third item in the list"),
    (["scroll down"], "scroll down"),
    (["when the update banner appears, click dismiss"], "when the update banner appears click dismiss"),
    (["if a popup shows up, close it"], "if a popup shows up close it"),
]


def same(a: str, b: str) -> bool:
    return normalize(a).replace(" ", "") == normalize(b).replace(" ", "")


def build(segments) -> tuple[np.ndarray, int]:
    parts = [np.zeros(int(0.3 * 16000), np.float32)]
    for s in segments:
        if isinstance(s, int):
            parts.append(np.zeros(int(s / 1000 * 16000), np.float32))
        else:
            a = load(synth(s))
            a = a[: speech_end_index(a)]
            # trim leading silence too, so gaps are exactly what we ask for
            lead = len(a) - len(np.trim_zeros(np.where(np.abs(a) > 0.01, a, 0), "f"))
            parts.append(a[lead:])
    speech = np.concatenate(parts)
    end = len(speech)
    audio = np.concatenate([speech, np.zeros(int(2.0 * 16000), np.float32)])
    return audio, end


def run_mode(endpointing: str, repeats: int) -> list[dict]:
    cfg = Config().with_(endpointing=endpointing)
    tel = Telemetry()
    mic = VirtualMic()
    events: queue.Queue = queue.Queue()
    hearing = Hearing(mic, cfg, tel, emit=events.put)
    hearing.start()
    time.sleep(0.5)
    rows = []
    for segs, expected in UTTERANCES:
        audio, end = build(segs)
        for _ in range(repeats):
            while not events.empty():
                events.get_nowait()
            t_play = time.perf_counter()
            mic.play(audio, speech_end_sample=end)
            commits = []
            first_partial_t = None
            deadline = time.perf_counter() + len(audio) / 16000 + 2.5
            while time.perf_counter() < deadline:
                try:
                    e = events.get(timeout=0.05)
                except queue.Empty:
                    if commits and not mic.playing.is_set():
                        break
                    continue
                if e.kind == "partial" and first_partial_t is None:
                    first_partial_t = e.t
                if e.kind == "commit":
                    commits.append(e)
            checks = [ev["args"] for ev in tel.events() if ev["name"] == "hear.turn_check" and ev["t"] >= t_play]
            t_end = mic.last_speech_end_t
            final = commits[-1] if commits else None
            rows.append(
                {
                    "mode": endpointing,
                    "utterance": " … ".join(s for s in segs if isinstance(s, str)),
                    "has_pause": any(isinstance(s, int) or "[pause" in str(s) for s in segs),
                    "commits": len(commits),
                    "premature": len(commits) > 1 or (final is not None and normalize(final.text) != normalize(expected) and len(commits) > 1),
                    "latency_ms": None if final is None or t_end is None else (final.t - t_end) * 1000,
                    "text": final.text if final else "",
                    "correct": final is not None and same(final.text, expected),
                    "p_turn": final.p_turn if final else None,
                    "turn_checks": [(round(c["p"], 2), round(c["silence_ms"]), c["text"]) for c in checks],
                }
            )
            time.sleep(0.4)
    hearing.stop()
    mic.stop()
    return rows


def summarize(rows: list[dict]) -> None:
    for mode in sorted({r["mode"] for r in rows}):
        rs = [r for r in rows if r["mode"] == mode]
        lat = [r["latency_ms"] for r in rs if r["latency_ms"] is not None]
        print(
            f"{mode:11s} n={len(rs)} last-word->commit p50={statistics.median(lat):.0f} ms "
            f"p90={np.percentile(lat, 90):.0f} ms  correct={sum(r['correct'] for r in rs)}/{len(rs)} "
            f"premature-commits={sum(r['commits'] > 1 for r in rs)}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    rows = []
    for mode in ("fixed", "smart_turn"):
        rows += run_mode(mode, args.repeats)
    OUT.mkdir(exist_ok=True)
    (OUT / "hearing.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    summarize(rows)
    for r in rows:
        if not r["correct"] or r["commits"] > 1:
            print("  !", r["mode"], r["utterance"], "->", repr(r["text"]), "commits", r["commits"], r.get("turn_checks"))


if __name__ == "__main__":
    main()
