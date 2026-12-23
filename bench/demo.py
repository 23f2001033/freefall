"""Demo for screen recordings: the arena, the live agent, and the HUD visible to recorders.

    python -m bench.demo              # live: you speak; the header suggests what to say
    python -m bench.demo --scripted   # the synthesized voice runs the benchmark scenarios (repeatable takes)

Start your screen recorder first (Win+Alt+R with Xbox Game Bar, or OBS). The agent
really moves the mouse and types. Shift+Esc stops the current task, Ctrl+C quits.

Scripted mode plays one trial of each benchmark scenario through bench.run's own
trial runner (same layouts, audio and perturbations as the benchmark) and shows the
measured latency in the header after each one.

Live mode:
- after each action the header shows the time from your last word to the action,
  then a fresh layout and a new suggestion;
- saying anything with "banner" in it makes the update banner appear 3 s later;
- saying "move" or "moving" shifts the layout 120 ms after the model call goes out,
  i.e. while coordinates are being generated, which shows the target guard. Name a
  colour ("click the blue export button"): the layout has a same-label decoy, so
  the accessibility fast path cannot answer and the model has to look.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys

from bench.run import Arena, make_trial, run_trial
from freefall.agent import Agent
from freefall.config import Config
from freefall.core.telemetry import Telemetry, now
from freefall.core.win import make_dpi_aware
from freefall.hear.asr import normalize
from freefall.hear.sources import VirtualMic
from freefall.hud import Hud

SCRIPT = [("click", 0), ("correction", 0), ("type", 1), ("react", 0), ("moving", 0)]


def result_caption(row: dict) -> str:
    if not row["success"]:
        return "\u2717 missed (see the trace in runs/trace-demo.json)"
    if row["scenario"] == "react" and row["reaction_ms"] is not None:
        calls = row.get("calls_waiting")
        waiting = "" if calls is None else ", no model calls while waiting" if calls == 0 else f", {calls} model calls while waiting"
        return f"\u2713 banner appeared \u2192 Dismiss clicked in {row['reaction_ms']:.0f} ms{waiting}"
    how = "accessibility fast path, no model call" if row["fast_path"] else (
        "target moved mid-generation: guard followed it" if row["relocated"] else
        "target moved: guard replanned" if row["stale"] else "")
    lat = f"{row['latency_ms']:.0f} ms from the last word to the first action" if row["latency_ms"] is not None else "done"
    return f"\u2713 {lat}" + (f"  \u00B7  {how}" if how else "")


async def scripted(agent: Agent, arena: Arena, mic: VirtualMic, tel: Telemetry) -> None:
    for k, (scenario, n) in enumerate(SCRIPT):
        trial = make_trial(scenario, n, seed=500 + k)
        trial.spec["caption"] = f"Freefall demo  \u00B7  \u201c{trial.utterance}\u201d"
        row = await run_trial(agent, arena, mic, tel, trial)
        print(f"{scenario:<11} success={row['success']} latency={row['latency_ms']} ms  {row['commit_text']!r}", flush=True)
        await arena.send(type="caption", text=result_caption(row))
        await asyncio.sleep(3.0)  # let the viewer read it
    await arena.send(type="blank", text="Freefall demo  \u00B7  done")
    await asyncio.sleep(3)


async def live(agent: Agent, arena: Arena, tel: Telemetry) -> None:
    rng = random.Random()
    loop = asyncio.get_running_loop()
    st: dict = {}  # per-layout state, reset for every fresh layout

    def send_later(delay: float, **msg) -> None:
        loop.call_later(delay, lambda: asyncio.ensure_future(arena.send(**msg)))

    def on_event(ev: dict) -> None:  # telemetry subscriber; these events fire on the event loop thread
        name, args = ev["name"], ev["args"]
        words = normalize(args.get("text") or "").split()
        if name in ("intent.partial", "intent.commit") and ("move" in words or "moving" in words) and "shifted" not in st:
            st["arm_shift"] = True  # partials too: a speculative call may go out before the commit
        if name == "intent.commit":
            st["t_voice"] = args.get("t_voice")
            if "banner" in words and "bannered" not in st:
                st["arm_banner"] = True
        elif name == "model.request" and st.pop("arm_shift", False):
            st["shifted"] = True
            send_later(0.12, type="shift")
        elif name == "task.start" and st.pop("arm_banner", False):
            st["bannered"] = True
            send_later(3.0, type="banner")
        elif name == "watch.armed":
            st["t_voice"] = None  # the action will be a reaction to the screen, not to the voice
        elif name == "exec.dispatch":
            if st.get("t_banner") is not None:
                ms = (ev["t"] - st.pop("t_banner")) * 1000
                send_later(0, type="caption", text=f"\u2713 banner appeared \u2192 first action in {ms:.0f} ms")
            elif st.get("t_voice") is not None:
                ms = (ev["t"] - st.pop("t_voice")) * 1000
                send_later(0, type="caption", text=f"\u2713 about {ms:.0f} ms from your last word to the first action")

    tel.subscribe(on_event)
    seed = rng.randrange(10_000)
    while True:
        trial = make_trial("moving", 0, seed=seed)  # 14 buttons plus a same-label decoy in another colour
        spec, buttons = trial.spec, [b for b in trial.spec["buttons"] if b["id"] != "decoy"]
        a, b, c = rng.sample(buttons, 3)
        tips = [
            f"click {a['label'].lower()}",
            trial.utterance + " while it is moving",
            f"click {b['label'].lower()}, no wait, click {c['label'].lower()}",
            "search for wireless headphones",
            "when the update banner appears, click dismiss",
        ]
        spec.update(scenario="demo", trial=0, animate=True, caption="Try: \u201c" + rng.choice(tips) + "\u201d")
        st.clear()
        await arena.setup(spec)
        while True:
            ev = await arena.events.get()
            if ev["type"] == "banner_shown":
                st["t_banner"] = ev["t"]
            elif ev["type"] in ("click", "submit"):
                break
        await asyncio.sleep(2.5)  # time to read the result caption
        seed += 1


async def main_async(args) -> None:
    make_dpi_aware()
    tel = Telemetry()
    arena = Arena()
    await arena.start()
    await asyncio.sleep(1.5)
    mic = VirtualMic() if args.scripted else None
    cfg = Config.from_env(hud=False)
    agent = Agent(cfg, audio=mic, tel=tel)
    await agent.start()
    hud = Hud(agent, recordable=True, pos=args.hud_pos)
    hud.start()
    await arena.focus()
    await asyncio.sleep(1.0)
    t0 = now()
    try:
        if args.scripted:
            await scripted(agent, arena, mic, tel)
        else:
            await live(agent, arena, tel)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        hud.stop()
        await agent.stop(trace=cfg.trace_dir / "trace-demo.json")
        if mic:
            mic.stop()
        await arena.stop()
        print(f"demo ran {now() - t0:.0f} s; trace: {cfg.trace_dir / 'trace-demo.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scripted", action="store_true", help="synthesized voice runs one trial of each scenario")
    ap.add_argument("--hud-pos", default="bottom-left", choices=["top-left", "top-right", "bottom-left", "bottom-right"])
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
