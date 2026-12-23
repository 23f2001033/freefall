"""Benchmark harness: real screen, real input, real ASR, real model. Same audio for every agent.

    python -m bench.run                         # traditional vs freefall, all scenarios
    python -m bench.run --ladder                # ablation ladder on the click scenario
    python -m bench.run --agents freefall --scenarios click --repeats 3
    python -m bench.run --scenarios watch --repeats 3   # Q4: wait 20 s for a banner on a busy screen
    python -m bench.run --idle 60                        # Q4: nobody speaks for 60 s, screen animating

The Arena (bench/arena/index.html) opens full-screen in Edge and reports ground
truth (which button was clicked, what was searched) over a WebSocket. Each
utterance is synthesized once (Windows speech engine) and streamed in real time
through the agent's own hearing pipeline via a virtual microphone. "Latency" is
last spoken word -> first OS input event.

WARNING: this takes over the mouse and keyboard while it runs. Hands off.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from bench.tts import load, synth
from freefall.agent import Agent
from freefall.baseline import SequentialAgent
from freefall.config import Config
from freefall.core.telemetry import Telemetry, now
from freefall.core.win import make_dpi_aware
from freefall.hear.sources import VirtualMic, speech_end_index

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PORT = 8777
FAKE_MODEL = False  # --fake: harness smoke test without model calls (never used for reported numbers)

LABELS = ["Export", "Archive", "Refresh", "Invoice", "Reports", "Upload", "Share", "Delete", "Merge", "Filter", "Print",
          "Publish", "Preview", "Backup", "Rename", "Schedule", "Approve", "Download", "Compare", "Invite"]
COLORS = ["blue", "red", "green", "orange", "purple", "gray", "teal", "pink"]
WORDS = ["headphones", "invoices", "weather", "quarterly report", "keyboard", "flights to paris", "budget"]

FULL = {}
LADDER = [
    ("traditional", None),
    ("+streaming", dict(endpointing="fixed", concurrent_perception=False, preencode=False, speculate=False, guard=False,
                        relocalize=False, uia_index=False, fast_path=False, act_grace_ms=0)),
    ("+live perception", dict(endpointing="fixed", speculate=False, uia_index=False, fast_path=False, act_grace_ms=0)),
    ("+smart turn", dict(speculate=False, uia_index=False, fast_path=False)),
    ("+speculation", dict(uia_index=False, fast_path=False)),
    ("+accessibility (full)", FULL),
]


# arena server
class Arena:
    def __init__(self) -> None:
        self.ws: web.WebSocketResponse | None = None
        self.events: asyncio.Queue = asyncio.Queue()
        self.connected = asyncio.Event()
        self.proc: subprocess.Popen | None = None
        self.hello: dict = {}

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/", lambda r: web.FileResponse(HERE / "arena" / "index.html"))
        app.router.add_get("/ws", self._ws)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", PORT).start()
        self._launch()
        await asyncio.wait_for(self.connected.wait(), 30)
        await self.focus()

    async def focus(self) -> None:
        from freefall.core.win import bring_to_front, find_window

        for _ in range(50):
            hwnd = find_window("Freefall Arena")
            if hwnd:
                bring_to_front(hwnd)
                return
            await asyncio.sleep(0.1)

    def _launch(self) -> None:
        edge = next(
            (p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"] if os.path.exists(p)),
            "msedge",
        )
        profile = Path(tempfile.gettempdir()) / "freefall-arena-profile"
        self.proc = subprocess.Popen(
            [edge, f"--app=http://127.0.0.1:{PORT}/", "--start-fullscreen", f"--user-data-dir={profile}", "--no-first-run",
             "--no-default-browser-check", "--force-renderer-accessibility", "--disable-features=Translate,msEdgeSidebarV2,CalculateNativeWinOcclusion",
             "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding", "--disable-background-timer-throttling"]
        )

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws = ws
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                ev = json.loads(msg.data)
                ev["t"] = now()
                if ev.get("type") == "hello":
                    self.hello = ev
                    self.connected.set()
                else:
                    self.events.put_nowait(ev)
        return ws

    async def send(self, **msg) -> None:
        assert self.ws is not None
        await self.ws.send_str(json.dumps(msg))

    def drain(self) -> None:
        while not self.events.empty():
            self.events.get_nowait()

    async def setup(self, spec: dict) -> None:
        self.drain()
        await self.send(type="setup", **spec)
        while True:
            ev = await asyncio.wait_for(self.events.get(), 10)
            if ev["type"] == "ready":
                return

    async def stop(self) -> None:
        if self.proc:
            self.proc.terminate()
        await self.runner.cleanup()


# trials
@dataclass
class Trial:
    scenario: str
    n: int
    utterance: str
    spec: dict
    target: str = ""  # button id (or search value for "type")
    avoid: str = ""  # button id that must NOT be clicked (correction scenario)
    perturb: str = ""  # shift | banner
    timeout: float = 9.0
    meta: dict = field(default_factory=dict)


def make_trial(scenario: str, n: int, seed: int) -> Trial:
    r = random.Random(seed)
    labels = r.sample(LABELS, 14)
    buttons = [{"id": f"b{i}", "label": lab, "color": r.choice(COLORS)} for i, lab in enumerate(labels)]
    spec = {"scenario": scenario, "trial": n, "seed": seed, "buttons": buttons}
    tgt = buttons[0]
    if scenario == "click":
        if n % 2:  # half the trials have a same-label decoy in another color: needs vision to disambiguate
            decoy_color = r.choice([c for c in COLORS if c != tgt["color"]])
            buttons.append({"id": "decoy", "label": tgt["label"], "color": decoy_color})
            utt = f"click the {tgt['color']} {tgt['label'].lower()} button"
        else:
            utt = f"click {tgt['label'].lower()}"
        return Trial(scenario, n, utt, spec, target=tgt["id"])
    if scenario == "moving":
        # Q2. The same-label decoy makes it a vision task for every agent: the accessibility fast
        # path cannot resolve "click the blue export" when two Export buttons exist, so the model
        # really is generating coordinates when the layout shifts.
        decoy_color = r.choice([c for c in COLORS if c != tgt["color"]])
        buttons.append({"id": "decoy", "label": tgt["label"], "color": decoy_color})
        utt = f"click the {tgt['color']} {tgt['label'].lower()} button"
        return Trial(scenario, n, utt, spec, target=tgt["id"], perturb="shift")
    if scenario == "correction":
        other = buttons[1]
        utt = f"click {other['label'].lower()}, no wait, click {tgt['label'].lower()}"
        return Trial(scenario, n, utt, spec, target=tgt["id"], avoid=other["id"])
    if scenario == "type":
        word = WORDS[n % len(WORDS)]
        return Trial(scenario, n, f"search for {word}", spec, target=word, timeout=12.0)
    if scenario == "react":
        spec["animate"] = True
        return Trial(scenario, n, "when the update banner appears, click dismiss", spec, target="dismiss", perturb="banner", timeout=14.0)
    if scenario == "watch":  # Q4: a long wait on a busy screen (ticker + rotating promo), then the banner
        spec["animate"] = spec["busy"] = True
        return Trial(scenario, n, "when the update banner appears, click dismiss", spec, target="dismiss", perturb="banner",
                     timeout=34.0, meta={"banner_delay": 20.0})
    raise ValueError(scenario)


def utterance_audio(text: str) -> tuple[np.ndarray, int]:
    a = load(synth(text))
    end = speech_end_index(a)
    lead = np.zeros(int(0.2 * 16000), np.float32)
    tail = np.zeros(int(1.5 * 16000), np.float32)
    return np.concatenate([lead, a[:end], tail]), len(lead) + end


PACE_SLOTS = 10  # free-tier quota: start every trial with at least this many request slots free


async def run_trial(agent, arena: Arena, mic: VirtualMic, tel: Telemetry, trial: Trial) -> dict:
    budget = getattr(agent.model, "budget", None)
    paced = await budget.wait_for(PACE_SLOTS) if budget is not None else 0.0  # before t0: never part of a latency
    await arena.setup(trial.spec)
    await asyncio.sleep(0.7)  # screen settles, accessibility snapshot refreshes
    usage0 = dict(agent.model.usage)
    t0 = now()
    events: list[dict] = []
    unsub = tel.subscribe(lambda ev: events.append(ev) if ev["t"] >= t0 else None)
    audio, end = utterance_audio(trial.utterance)
    speech_end = asyncio.get_running_loop().create_future()
    loop = asyncio.get_running_loop()
    mic.play(audio, end, on_speech_end=lambda t: loop.call_soon_threadsafe(lambda: speech_end.done() or speech_end.set_result(t)))

    perturb_t: dict[str, float] = {}

    async def perturb() -> None:
        if trial.perturb == "shift":
            # Shift the layout 120 ms after the agent's model request goes out, i.e. while coordinates are being generated.
            while not any(e["name"] == "model.request" for e in events):
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.12)
            perturb_t["sent"] = now()
            await arena.send(type="shift")
        elif trial.perturb == "banner":
            while not any(e["name"] == "task.start" for e in events):
                await asyncio.sleep(0.01)
            await asyncio.sleep(trial.meta.get("banner_delay") or random.Random(trial.spec["seed"]).uniform(2.0, 3.5))
            perturb_t["sent"] = now()
            await arena.send(type="banner")

    ptask = asyncio.create_task(perturb())
    clicks: list[dict] = []
    submits: list[dict] = []
    misses: list[dict] = []
    shown_t = None
    success_t = None
    deadline = now() + trial.timeout
    while now() < deadline and success_t is None:
        try:
            ev = await asyncio.wait_for(arena.events.get(), 0.1)
        except TimeoutError:
            continue
        if ev["type"] == "click":
            clicks.append(ev)
            if ev["id"] == trial.target and not (trial.avoid and any(c["id"] == trial.avoid for c in clicks)):
                success_t = ev["t"]
        elif ev["type"] == "submit":
            submits.append(ev)
            if trial.scenario == "type" and ev["value"].strip().lower() == trial.target:
                success_t = ev["t"]
        elif ev["type"] == "miss":
            misses.append(ev)
        elif ev["type"] in ("banner_shown", "shifted"):
            shown_t = ev["t"]
    ptask.cancel()
    # let the agent finish its task (or stop it) before the next trial
    await agent.wait_idle(timeout=2.0)
    task = agent.current_task
    if task is not None and task.active:
        task.cancel()
    if hasattr(agent, "executor"):
        agent.executor.flush()
    await asyncio.sleep(0.3)
    unsub()

    t_end = speech_end.result() if speech_end.done() else None
    def first(name, after=None, pred=None):
        for e in events:
            if e["name"] == name and (after is None or e["t"] >= after) and (pred is None or pred(e)):
                return e["t"]
        return None
    t_dispatch = first("exec.dispatch")
    t_commit = first("intent.commit")
    t_req = first("model.request")
    t_cmd = first("model.first_command")
    def ms(a, b):
        return None if a is None or b is None else round((a - b) * 1000, 1)

    usage1 = agent.model.usage
    row = {
        "scenario": trial.scenario,
        "trial": trial.n,
        "utterance": trial.utterance,
        "success": success_t is not None,
        "latency_ms": ms(t_dispatch, t_end),  # last word -> first OS input
        "task_ms": ms(success_t, t_end),
        "commit_ms": ms(t_commit, t_end),
        "model_first_cmd_ms": ms(t_cmd, first("model.request", pred=lambda e: True)),
        "request_after_end_ms": ms(t_req, t_end),
        "reaction_ms": ms(first("exec.dispatch", after=shown_t), shown_t) if trial.perturb == "banner" else None,
        "calls": usage1["calls"] - usage0["calls"],
        "cancelled": usage1.get("cancelled", 0) - usage0.get("cancelled", 0),
        "input_tokens": usage1["input_tokens"] - usage0["input_tokens"],
        "output_tokens": usage1["output_tokens"] - usage0["output_tokens"],
        "wrong_clicks": sum(1 for c in clicks if c["id"] != trial.target),
        "misses": len(misses),
        "relocated": sum(e["name"] == "guard.relocated" for e in events),
        "stale": sum(e["name"] == "exec.stale" for e in events),
        "spec_hit": any(e["name"] == "spec.hit" for e in events),
        "fast_path": any(e["name"] == "fast_path.hit" for e in events),
        "commit_text": next((e["args"].get("text") for e in events if e["name"] == "intent.commit"), None),
        # Q4: model calls made while waiting for the banner (task started, banner not yet shown)
        "calls_waiting": None if trial.perturb != "banner" or shown_t is None else sum(
            1 for e in events if e["name"] == "model.request" and (first("task.start") or shown_t) <= e["t"] < shown_t),
        "wait_s": None if trial.perturb != "banner" or shown_t is None or first("task.start") is None else round(shown_t - first("task.start"), 2),
        "keepalives": sum(e["name"] == "model.warmup" for e in events),
        # failed model calls (e.g. 429 rate limit on a free-tier key): such trials say nothing about latency
        "model_errors": sum(e["name"] in ("model.error", "infer.error") for e in events),
        "retries": sum(e["name"] == "model.retry" for e in events),
        "quota_wait_ms": round(sum(e["args"].get("ms", 0) for e in events if e["name"] == "model.quota_wait"), 1),
        "spec_skipped": sum(e["name"] == "spec.skipped" for e in events),
        "paced_s": round(paced, 1),
    }
    return row


async def run_idle(label: str, overrides: dict | None, seconds: float, arena: Arena, out) -> dict:
    """Q4 at rest: nobody speaks; the screen keeps changing. What does staying aware cost?"""
    tel = Telemetry()
    mic = VirtualMic()
    agent = make_agent(overrides, mic, tel)
    await agent.start()
    spec = make_trial("click", 0, seed=4242).spec | {"scenario": "idle", "animate": True, "busy": True}
    await arena.setup(spec)
    await asyncio.sleep(1.0)
    events: list[dict] = []
    t0 = now()
    unsub = tel.subscribe(lambda ev: events.append(ev) if ev["t"] >= t0 else None)
    usage0 = dict(agent.model.usage)
    obs = getattr(agent, "observer", None)
    s0 = obs.stats() if obs else {"captured": 0, "published": 0}
    cpu0 = time.process_time()
    await asyncio.sleep(seconds)
    cpu = time.process_time() - cpu0
    wall = now() - t0
    s1 = obs.stats() if obs else {"captured": 0, "published": 0}
    unsub()
    row = {
        "scenario": "idle", "agent": label, "seconds": round(wall, 1),
        "calls": agent.model.usage["calls"] - usage0["calls"],
        "input_tokens": agent.model.usage["input_tokens"] - usage0["input_tokens"],
        "keepalives": sum(e["name"] == "model.warmup" for e in events),
        "frames_captured": s1["captured"] - s0["captured"],
        "frames_changed": s1["published"] - s0["published"],
        "significant_changes": sum(e["name"] == "screen.change" and e["args"].get("sig") for e in events),
        "cpu_pct_of_one_core": round(100 * cpu / wall, 1),
    }
    out.write(json.dumps(row) + "\n")
    out.flush()
    print("  ", row, flush=True)
    await agent.stop()
    mic.stop()
    return row


def make_agent(overrides: dict | None, mic: VirtualMic, tel: Telemetry):
    """overrides None -> the traditional sequential loop; a dict -> Freefall with those config changes."""
    base = Config.from_env(hud=False)
    model = None
    if FAKE_MODEL:
        from freefall.think.fake import FakeModel

        model = FakeModel("say harness smoke test (fake model)\ndone\n", ttft_s=0.5)
    if overrides is None:
        return SequentialAgent(base, audio=mic, tel=tel, model=model)
    return Agent(base.with_(**overrides), audio=mic, tel=tel, model=model)


async def run_agent(label: str, overrides: dict | None, trials: list[Trial], arena: Arena, out) -> list[dict]:
    tel = Telemetry()
    mic = VirtualMic()
    agent = make_agent(overrides, mic, tel)
    await agent.start()
    await asyncio.sleep(1.0)
    rows = []
    try:
        for tr in trials:
            row = await run_trial(agent, arena, mic, tel, tr)
            row["agent"] = label
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(
                f"  {label:24s} {tr.scenario:10s} #{tr.n:<2d} {'OK ' if row['success'] else 'FAIL'} "
                f"latency={row['latency_ms']}ms task={row['task_ms']}ms commit={row['commit_ms']}ms calls={row['calls']} "
                f"{'spec ' if row['spec_hit'] else ''}{'fast ' if row['fast_path'] else ''}{'reloc ' if row['relocated'] else ''}"
                f"{'wrong=' + str(row['wrong_clicks']) if row['wrong_clicks'] else ''}  heard={row['commit_text']!r}",
                flush=True,
            )
    finally:
        trace = RESULTS / f"trace-{label.replace(' ', '_').replace('+', 'plus').replace('(', '').replace(')', '')}.json"
        await agent.stop(trace=trace)
        mic.stop()
    return rows


async def main_async(args) -> None:
    make_dpi_aware()
    RESULTS.mkdir(exist_ok=True)
    arena = Arena()
    await arena.start()
    await asyncio.sleep(2.0)
    print("arena connected:", arena.hello)
    scenarios = args.scenarios.split(",")
    trials = [make_trial(s, i, seed=1000 * (k + 1) + i) for k, s in enumerate(scenarios) for i in range(args.repeats)]
    if args.ladder:
        configs = LADDER
    else:
        configs = [(a, None if a == "traditional" else FULL) for a in args.agents.split(",")]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    kind = "idle" if args.idle else ("ladder" if args.ladder else "main")
    path = RESULTS / f"{args.tag or kind}-{stamp}.jsonl"
    with open(path, "w") as out:
        if args.idle:
            for label, ov in configs:
                print(f"== {label} idle {args.idle:.0f} s")
                await run_idle(label, ov, args.idle, arena, out)
            configs = []
        for label, ov in configs:
            print(f"== {label}")
            await run_agent(label, ov, trials, arena, out)
    await arena.send(type="blank", text="benchmark finished")
    await asyncio.sleep(0.5)
    await arena.stop()
    print("results:", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="traditional,freefall")
    ap.add_argument("--scenarios", default="click,moving,correction,type,react")
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--idle", type=float, default=0, help="measure N seconds of idle awareness per agent instead of tasks")
    ap.add_argument("--fake", action="store_true", help="smoke-test the harness with a scripted model")
    args = ap.parse_args()
    global FAKE_MODEL
    FAKE_MODEL = args.fake
    if args.ladder and args.scenarios == "click,moving,correction,type,react":
        args.scenarios = "click"
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
