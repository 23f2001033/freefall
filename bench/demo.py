"""Demo for screen recordings: the arena, the live agent, and the HUD visible to recorders.

    python -m bench.demo              # live: you speak; the header suggests what to say
    python -m bench.demo --scripted   # the synthesized voice speaks a fixed sequence (repeatable takes)

Start your screen recorder first (Win+Alt+R with Xbox Game Bar, or OBS). The agent
really moves the mouse and types. Shift+Esc stops the current task, Ctrl+C quits.

Live mode:
- after each successful action the arena shows a fresh layout and a new suggestion;
- saying anything with "banner" in it makes the update banner appear 3 s later;
- saying "move" or "moving" in a click command shifts the layout while the model is
  still generating, which shows the target guard.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys

from bench.run import Arena, make_trial, utterance_audio
from freefall.agent import Agent
from freefall.config import Config
from freefall.core.telemetry import Telemetry, now
from freefall.core.win import make_dpi_aware
from freefall.hear.sources import VirtualMic
from freefall.hud import Hud


def layout(seed: int, caption: str, **extra) -> tuple[dict, list[dict]]:
    spec = make_trial("click", 0, seed=seed).spec
    spec.update(scenario="demo", trial=0, caption=caption, **extra)
    spec["buttons"] = [b for b in spec["buttons"] if b["id"] != "decoy"]
    return spec, spec["buttons"]


def suggestions(buttons: list[dict], rng: random.Random) -> list[str]:
    a, b, c = rng.sample(buttons, 3)
    return [
        f"click the {a['color']} {a['label'].lower()} button",
        f"click {b['label'].lower()}, no wait, click {c['label'].lower()}",
        "search for wireless headphones",
        "when the update banner appears, click dismiss",
        f"click the {c['label'].lower()} button while it is moving",
    ]


async def wait_ack(arena: Arena, timeout: float) -> dict | None:
    """Next ground-truth event from the page that ends a step (a click or a search)."""
    end = now() + timeout
    while now() < end:
        try:
            ev = await asyncio.wait_for(arena.events.get(), 0.1)
        except TimeoutError:
            continue
        if ev["type"] in ("click", "submit"):
            return ev
    return None


async def scripted(agent: Agent, arena: Arena, mic: VirtualMic, tel: Telemetry) -> None:
    rng = random.Random(7)
    for i in range(5):
        spec, buttons = layout(100 + i, "")
        utt = suggestions(buttons, rng)[i]
        spec["caption"] = f"Freefall demo · \u201c{utt}\u201d"
        if "banner" in utt:
            spec["animate"] = spec["busy"] = True
        await arena.setup(spec)
        await asyncio.sleep(1.5)
        moving = "moving" in utt
        utt_spoken = utt.replace(" while it is moving", "")
        audio, end = utterance_audio(utt_spoken)
        events: list[dict] = []
        t0 = now()
        unsub = tel.subscribe(lambda ev, evs=events, t0=t0: evs.append(ev) if ev["t"] >= t0 else None)
        mic.play(audio, end)

        async def perturb(utt=utt, moving=moving, events=events) -> None:
            if moving:
                while not any(e["name"] == "model.request" for e in events):
                    await asyncio.sleep(0.005)
                await asyncio.sleep(0.12)
                await arena.send(type="shift")
            elif "banner" in utt:
                while not any(e["name"] == "task.start" for e in events):
                    await asyncio.sleep(0.01)
                await asyncio.sleep(4.0)
                await arena.send(type="banner")

        p = asyncio.create_task(perturb())
        await wait_ack(arena, 15.0)
        p.cancel()
        unsub()
        await agent.wait_idle(timeout=3.0)
        await asyncio.sleep(2.5)  # let the viewer read the HUD
    await arena.send(type="blank", text="Freefall demo · done")
    await asyncio.sleep(3)


async def live(agent: Agent, arena: Arena, tel: Telemetry) -> None:
    rng = random.Random()
    pending: dict = {}

    def on_event(ev: dict) -> None:
        if ev["name"] == "intent.commit":
            text = (ev["args"].get("text") or "").lower()
            pending["banner"] = "banner" in text
            pending["moving"] = "move" in text or "moving" in text
        elif ev["name"] == "model.request" and pending.pop("moving", False):
            asyncio.get_running_loop().call_later(0.12, lambda: asyncio.ensure_future(arena.send(type="shift")))
        elif ev["name"] == "task.start" and pending.pop("banner", False):
            asyncio.get_running_loop().call_later(3.0, lambda: asyncio.ensure_future(arena.send(type="banner")))

    tel.subscribe(on_event)
    seed = rng.randrange(10_000)
    while True:
        spec, buttons = layout(seed, "")
        tips = suggestions(buttons, rng)
        spec["caption"] = "Try: \u201c" + rng.choice(tips) + "\u201d"
        spec["animate"] = True
        await arena.setup(spec)
        ev = None
        while ev is None:
            ev = await wait_ack(arena, 3600)
        await asyncio.sleep(2.0)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scripted", action="store_true", help="synthesized voice speaks a fixed sequence")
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
