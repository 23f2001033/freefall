"""Headless pipeline benchmark: real speech pipeline, scripted model, synthetic screen, dry run.

    python -m bench.pipeline_bench --ttft 0.45 --repeats 2

What the user feels is (end of turn) + (model time to first command) + (our overhead),
minus whatever speculation hides. This bench fixes the model's time to first token
(`--ttft`) so the pipeline's own share can be measured and tuned without an API key,
without touching the screen, mouse or keyboard:

- audio: the same synthesized utterances as the arena, streamed in real time through
  the real VAD, ASR, Smart Turn and intent tracker (virtual microphone)
- screen: a synthetic frame source (no capture of the real desktop), accessibility off
- model: FakeModel replying with one click after `ttft` seconds
- execution: dry run (dispatch is recorded, no OS input)

Reported per utterance: last word -> commit, last word -> first dispatch, whether the
speculative call was adopted, model calls started and cancelled.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from bench.tts import load, synth
from freefall.agent import Agent
from freefall.config import Config
from freefall.core.telemetry import Telemetry, now
from freefall.hear.sources import VirtualMic, speech_end_index
from freefall.think.fake import FakeModel

OUT = Path(__file__).resolve().parent / "results" / "pipeline.jsonl"

UTTERANCES = [
    "click export",
    "click the blue export button",
    "click the red archive button",
    "search for invoices",
    "click archive, no wait, click export",
    "when the update banner appears, click dismiss",
    "open settings",
    "click the green approve button",
]


class SyntheticScreen:
    name = "synthetic"

    def __init__(self) -> None:
        self._served = False
        self._lock = threading.Lock()

    def grab(self):
        with self._lock:
            if self._served:
                return None  # unchanged, like DXGI
            self._served = True
        img = np.full((1080, 1920, 3), 235, np.uint8)
        cv2.rectangle(img, (330, 278), (470, 322), (200, 120, 40), -1)
        cv2.putText(img, "Export", (355, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return img

    def close(self) -> None:
        pass


def utterance_audio(text: str) -> tuple[np.ndarray, int]:
    a = load(synth(text))
    end = speech_end_index(a)
    lead = np.zeros(int(0.3 * 16000), np.float32)
    tail = np.zeros(int(1.6 * 16000), np.float32)
    return np.concatenate([lead, a[:end], tail]), len(lead) + end


async def run(label: str, overrides: dict, ttft: float, repeats: int, out) -> list[dict]:
    tel = Telemetry()
    mic = VirtualMic()
    model = FakeModel("click [278, 208] Export\ndone\n", ttft_s=ttft)
    cfg = Config.from_env(dry_run=True, hud=False, uia_index=False, fast_path=False, keepalive_s=0).with_(**overrides)
    agent = Agent(cfg, audio=mic, tel=tel, model=model, screen_factory=SyntheticScreen)
    await agent.start()
    await asyncio.sleep(1.0)
    rows = []
    loop = asyncio.get_running_loop()
    try:
        for rep in range(repeats):
            for text in UTTERANCES:
                audio, end = utterance_audio(text)
                events: list[dict] = []
                t0 = now()
                unsub = tel.subscribe(lambda ev, evs=events, t0=t0: evs.append(ev) if ev["t"] >= t0 else None)
                calls0, canc0 = model.usage["calls"], model.usage["cancelled"]
                fut = loop.create_future()
                mic.play(audio, end, on_speech_end=lambda t, f=fut: loop.call_soon_threadsafe(lambda: f.done() or f.set_result(t)))
                await asyncio.sleep(len(audio) / 16000 + 0.4)
                await agent.wait_idle(timeout=3.0)
                unsub()
                t_end = fut.result() if fut.done() else None

                def first(name, evs=events):
                    return next((e["t"] for e in evs if e["name"] == name), None)

                def ms(a, b):
                    return None if a is None or b is None else round((a - b) * 1000, 1)

                spec_start = first("spec.start")
                row = {
                    "config": label, "ttft_ms": ttft * 1000, "utterance": text, "repeat": rep,
                    "commit_ms": ms(first("intent.commit"), t_end),
                    "dispatch_ms": ms(first("exec.dispatch"), t_end),
                    "spec_start_ms": ms(spec_start, t_end),
                    "spec_hit": any(e["name"] == "spec.hit" for e in events),
                    "commits": sum(e["name"] == "intent.commit" for e in events),
                    "calls": model.usage["calls"] - calls0,
                    "cancelled": model.usage["cancelled"] - canc0,
                    "text": next((e["args"].get("text") for e in events if e["name"] == "intent.commit"), None),
                }
                rows.append(row)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"  {label:18s} {text[:40]:40s} commit={row['commit_ms']}  dispatch={row['dispatch_ms']}  "
                      f"spec={'hit' if row['spec_hit'] else '-'}@{row['spec_start_ms']}  calls={row['calls']} cancelled={row['cancelled']}", flush=True)
                task = agent.current_task
                if task is not None and task.active:
                    task.cancel()
                await asyncio.sleep(0.3)
    finally:
        await agent.stop()
        mic.stop()
    return rows


def summarize(rows: list[dict]) -> None:
    for label in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == label]
        d = [r["dispatch_ms"] for r in rs if r["dispatch_ms"] is not None]
        c = [r["commit_ms"] for r in rs if r["commit_ms"] is not None]
        q = lambda xs, p: float(np.percentile(xs, p)) if xs else float("nan")  # noqa: E731
        print(f"{label:18s} n={len(rs)}  commit p50={statistics.median(c):.0f}  dispatch p50={q(d, 50):.0f} p90={q(d, 90):.0f}  "
              f"spec hit {sum(r['spec_hit'] for r in rs)}/{len(rs)}  calls/utt {statistics.mean(r['calls'] for r in rs):.2f}  "
              f"cancelled/utt {statistics.mean(r['cancelled'] for r in rs):.2f}")


async def main_async(args) -> None:
    OUT.parent.mkdir(exist_ok=True)
    configs = {
        "full": {},
        "no speculation": {"speculate": False},
        "stable 0": {"spec_stable_ms": 0},
        "stable 0, partial 150": {"spec_stable_ms": 0, "partial_every_ms": 150},
        "stable 60, partial 150": {"spec_stable_ms": 60, "partial_every_ms": 150},
    }
    if args.only:
        configs = {k: v for k, v in configs.items() if k in args.only.split(";")}
    rows = []
    with open(OUT, "a") as out:
        for label, ov in configs.items():
            rows += await run(label + (f" [{args.tag}]" if args.tag else ""), ov, args.ttft, args.repeats, out)
    summarize(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttft", type=float, default=0.45, help="scripted model: seconds to first token")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", default="", help="config names separated by ;")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t = time.perf_counter()
    asyncio.run(main_async(args))
    print(f"({time.perf_counter() - t:.0f} s)")


if __name__ == "__main__":
    main()
