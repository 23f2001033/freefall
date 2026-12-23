"""Command line entry point.

    freefall run                 live agent: microphone + screen + real mouse/keyboard
    freefall run --text          type instructions instead of speaking
    freefall run --baseline      the traditional sequential loop, for comparison
    freefall run --dry-run       everything except touching the mouse/keyboard
    freefall doctor              check models, key, capture, microphone, UIA, model latency
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

from .config import ROOT, Config, gemini_api_key
from .core.telemetry import Telemetry


def _print_events(tel: Telemetry) -> None:
    keep = {
        "hear.partial": lambda a: f"  … {a.get('text')}",
        "intent.commit": lambda a: f"» \"{a.get('text')}\"" + (f"  (turn p={a['p']:.2f})" if a.get("p") is not None else ""),
        "spec.start": lambda a: f"  ⚡ speculating on \"{a.get('text')}\"",
        "spec.hit": lambda a: f"  ⚡ speculation adopted (head start {a['head_start_ms']:.0f} ms)",
        "spec.miss": lambda a: "  ⚡ speculation discarded (words changed)",
        "fast_path.hit": lambda a: f"  ↯ fast path: {a.get('label')}",
        "model.first_command": lambda a: f"  model: first command after {a['ms']:.0f} ms → {a.get('raw')}",
        "exec.dispatch": lambda a: f"  ✓ {a.get('raw')}"
        + (f"   [{a['since_speech_end_ms']:.0f} ms after last word]" if a.get("since_speech_end_ms") is not None else "")
        + (f"  ({a['verdict']})" if a.get("verdict") not in (None, "-", "same") else ""),
        "exec.stale": lambda a: f"  ✗ stale target ({a.get('reason')}), replanning",
        "guard.relocated": lambda a: f"  ↪ target moved ({a['dx']:+d},{a['dy']:+d}) px, following it",
        "task.done": lambda a: "  ✔ done",
        "task.failed": lambda a: f"  ! failed: {a.get('reason')}",
        "agent.say": lambda a: f"  agent: {a.get('text')}",
        "barge_in": lambda a: "  ⏸ you're speaking — holding actions",
        "model.error": lambda a: f"  ! model error: {a.get('err')}",
    }

    def cb(ev):
        f = keep.get(ev["name"])
        if f:
            try:
                print(f(ev.get("args", {})), flush=True)
            except Exception:
                pass

    tel.subscribe(cb)


async def _run(args: argparse.Namespace) -> int:
    cfg = Config.from_env(dry_run=args.dry_run)
    if args.model:
        cfg = cfg.with_(model=args.model)
    tel = Telemetry()
    _print_events(tel)
    audio = False if args.text else None
    if args.baseline:
        from .baseline import SequentialAgent

        agent = SequentialAgent(cfg, audio=audio, tel=tel)
    else:
        from .agent import Agent

        agent = Agent(cfg, audio=audio, tel=tel)
    print("starting… (Shift+Esc stops the current task; Ctrl+C quits)")
    await agent.start()
    hud = None
    if cfg.hud and not args.no_hud and not args.baseline:
        from .hud import Hud

        hud = Hud(agent, recordable=args.hud_recordable or cfg.hud_recordable, pos=args.hud_pos or cfg.hud_pos)
        hud.start()
    print("ready —", "type an instruction and press Enter" if args.text else "speak an instruction")
    trace = ROOT / "runs" / f"trace-{time.strftime('%Y%m%d-%H%M%S')}.json"
    try:
        if args.text:
            loop = asyncio.get_running_loop()
            while True:
                line = await loop.run_in_executor(None, sys.stdin.readline)
                if not line:
                    break
                line = line.strip()
                if line:
                    agent.say(line)
        else:
            await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if hud:
            hud.stop()
        await agent.stop(trace=trace)
        print(f"trace written to {trace} (open in https://ui.perfetto.dev)")
    return 0


async def _doctor(args: argparse.Namespace) -> int:
    from .config import MODELS_DIR
    from .core.win import make_dpi_aware, screen_size
    from .hear.asr import PARAKEET

    ok = True

    def check(name: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"  [{'ok' if good else '!!'}] {name}" + (f" — {detail}" if detail else ""))

    make_dpi_aware()
    print("models")
    for f in [MODELS_DIR / "silero_vad_v5.onnx", MODELS_DIR / "smart-turn-v3.2-cpu.onnx", PARAKEET / "encoder.int8.onnx"]:
        check(f.relative_to(MODELS_DIR).as_posix(), f.exists(), "" if f.exists() else "run: python scripts/download_models.py")
    print("screen")
    w, h = screen_size()
    check("physical resolution", True, f"{w}x{h}")
    try:
        from .perception.capture import DxgiSource

        src = DxgiSource()
        t0 = time.perf_counter()
        n = 0
        while time.perf_counter() - t0 < 1.0:
            if src.grab() is not None:
                n += 1
        src.close()
        check("DXGI capture", True, f"{n} changed frames/s on the current screen (unchanged frames cost nothing)")
    except Exception as e:
        check("DXGI capture", False, repr(e))
    print("microphone")
    try:
        import sounddevice as sd

        d = sd.query_devices(kind="input")
        check("default input", True, d["name"])
    except Exception as e:
        check("default input", False, repr(e))
    print("accessibility (UIA)")
    try:
        from .perception.uia import UiaIndex

        idx = UiaIndex(Telemetry())
        idx._build()
        s = idx._snapshot
        check("UIA snapshot", s is not None, f"{len(s.elements)} elements in {s.build_ms:.0f} ms ({s.window[:40]!r})" if s else "")
        idx.close()
    except Exception as e:
        check("UIA snapshot", False, repr(e))
    print("model")
    key = gemini_api_key()
    check("GEMINI_API_KEY", bool(key), "set" if key else "missing: put it in .env")
    if key:
        from .agent import make_model

        tel = Telemetry()
        cfg = Config.from_env()
        m = make_model(cfg, tel)
        try:
            cold = await m.warmup()
            warm = [await m.warmup() for _ in range(3)]
            check(f"{cfg.model} reachable", True, f"cold {cold * 1000:.0f} ms, warm {min(warm) * 1000:.0f} ms (tiny text request)")
        except Exception as e:
            check(f"{cfg.model} reachable", False, repr(e)[:200])
        await m.aclose()
    print("all good" if ok else "some checks failed")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="freefall", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the agent")
    r.add_argument("--text", action="store_true", help="type instructions instead of speaking")
    r.add_argument("--baseline", action="store_true", help="run the traditional sequential loop")
    r.add_argument("--dry-run", action="store_true", help="do not touch mouse/keyboard")
    r.add_argument("--no-hud", action="store_true")
    r.add_argument("--hud-recordable", action="store_true", help="let screen recorders see the HUD (the agent's frames mask it)")
    r.add_argument("--hud-pos", choices=["top-left", "top-right", "bottom-left", "bottom-right"], default=None)
    r.add_argument("--model", default=None)
    sub.add_parser("doctor", help="check the environment")
    args = p.parse_args(argv)
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if args.cmd == "run":
        return asyncio.run(_run(args))
    if args.cmd == "doctor":
        return asyncio.run(_doctor(args))
    return 1


if __name__ == "__main__":
    sys.exit(main())

