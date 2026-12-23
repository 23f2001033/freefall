"""Freefall: four concurrent loops (observe, listen, infer, execute).

    await gather(observe(), listen(), infer(), execute())

observe and listen are OS threads (capture and audio must never wait on Python
scheduling). infer and execute are asyncio tasks (cheap cancellation). They share
only versioned state: the newest-frame slot, the intent tracker and the task.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from .act.executor import Executor
from .act.guard import TargetGuard
from .config import Config, gemini_api_key
from .core.slot import LatestSlot
from .core.telemetry import Telemetry, now
from .core.win import IS_WIN, key_down, make_dpi_aware
from .hear.hearing import Hearing
from .hear.intent import IntentTracker
from .hear.sources import AudioSource, MicSource
from .perception.capture import MssSource, open_screen_source
from .perception.change import ChangeDetector
from .perception.frame import Frame
from .perception.observer import Observer, OnDemandCapture
from .think.thinker import Thinker


def make_model(cfg: Config, tel: Telemetry):
    from .think.gemini import GeminiModel

    return GeminiModel(
        api_key=gemini_api_key(),
        model=cfg.model,
        tel=tel,
        thinking_level=cfg.thinking_level,
        media_resolution=cfg.media_resolution,
        max_output_tokens=cfg.max_output_tokens,
        hedge_ms=cfg.hedge_ms,
        rpm_limit=cfg.rpm_limit,
    )


class Agent:
    def __init__(self, cfg: Config, audio: AudioSource | None | bool = None, model=None, tel: Telemetry | None = None, screen_factory=None):
        self.cfg = cfg
        self.tel = tel or Telemetry()
        self._audio = audio
        self.model = model
        self._screen_factory = screen_factory or (lambda: open_screen_source("dxgi"))
        self.observer: Observer | None = None
        self.hearing: Hearing | None = None
        self.index = None
        self.thinker: Thinker | None = None
        self._tasks: list[asyncio.Task] = []
        self.stopped = asyncio.Event()

    async def start(self) -> None:
        make_dpi_aware()
        cfg, tel = self.cfg, self.tel
        loop = asyncio.get_running_loop()
        self.frames: LatestSlot[Frame] = LatestSlot()
        det = ChangeDetector(tile=cfg.tile, pixel_thresh=cfg.pixel_thresh, tile_frac=cfg.tile_frac)
        on_demand = None
        if cfg.concurrent_perception:
            self.observer = Observer(
                self._screen_factory,
                self.frames,
                tel,
                fps=cfg.capture_fps,
                settle_ms=cfg.settle_ms,
                detector=det,
                significant_tiles=cfg.significant_tiles,
                preencode=(cfg.image_max_side, cfg.jpeg_quality) if cfg.preencode else None,
            )
            self.observer.on_change = lambda f, sig: loop.call_soon_threadsafe(self._on_change, f, sig)
            self.observer.on_settle = lambda f: loop.call_soon_threadsafe(self._on_settle, f)
            self.observer.start()
        else:
            on_demand = OnDemandCapture(MssSource(), det)

        if cfg.uia_index and IS_WIN:
            from .perception.uia import UiaIndex

            self.index = UiaIndex(tel)
            if not self.index.available:
                self.index = None
            else:
                self.index.refresh_async()

        self.intents = IntentTracker(tel)
        if self._audio is not False:
            src = self._audio if self._audio is not None else MicSource(cfg.mic_device)
            self.hearing = Hearing(src, cfg, tel, emit=lambda e: loop.call_soon_threadsafe(self.intents.handle, e))
            self.hearing.start()

        if self.model is None:
            self.model = make_model(cfg, tel)
        await self.model.warmup()

        guard = TargetGuard(relocalize=cfg.relocalize)
        self.executor = Executor(cfg, self.frames, tel, self.observer, guard, resolver=self.index.resolve if self.index else None)
        self.thinker = Thinker(cfg, self.model, self.frames, self.executor, self.intents, tel, self.observer, on_demand, self.index)
        self._tasks = [
            asyncio.create_task(self.thinker.run(), name="infer"),
            asyncio.create_task(self.executor.run(), name="execute"),
            asyncio.create_task(self._failsafe(), name="failsafe"),
        ]
        if cfg.keepalive_s > 0:
            self._tasks.append(asyncio.create_task(self.model.keepalive(cfg.keepalive_s), name="keepalive"))
        tel.instant("agent.ready", "main", mode="freefall")

    def _on_change(self, frame: Frame, significant: bool) -> None:
        if significant and self.index is not None:
            self.index.screen_changed_t = frame.t
        if self.thinker is not None:  # frames arrive while start() is still warming the model
            self.thinker.on_screen(frame, significant)

    def _on_settle(self, frame: Frame) -> None:
        if self.index is not None:
            self.index.refresh_async()
        if self.thinker is not None:
            self.thinker.poke()

    async def _failsafe(self) -> None:
        """Shift+Esc: stop acting immediately (cancel the task, flush the queue)."""
        if not IS_WIN:
            return
        while True:
            await asyncio.sleep(0.03)
            if key_down(0x10) and key_down(0x1B):
                task = self.thinker.task
                if task is not None and task.active:
                    task.cancel()
                self.executor.flush()
                self.tel.instant("failsafe", "main")
                await asyncio.sleep(0.5)

    # convenience
    def say(self, text: str, t_last_voice: float | None = None) -> None:
        """Typed instruction (skips speech)."""
        self.intents.inject(text, t_last_voice)

    @property
    def current_task(self):
        return self.thinker.task

    async def wait_idle(self, timeout: float = 15.0) -> str:
        """Wait until the current task is no longer active. Returns its final status."""
        deadline = now() + timeout
        while now() < deadline:
            t = self.thinker.task
            if t is not None and not t.active:
                return t.status
            await asyncio.sleep(0.02)
        return "timeout"

    async def stop(self, trace: str | Path | None = None) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.observer:
            self.observer.stop()
        if self.hearing:
            self.hearing.stop()
        if self.index is not None:
            self.index.close()
        if trace:
            self.tel.export_chrome(trace)
        try:
            await self.model.aclose()
        except Exception:
            pass
        self.stopped.set()
