"""The traditional sequential computer-use loop (the benchmark baseline).

    wait for the final transcript (fixed silence timeout)
    loop:
        screenshot -> encode -> send to model -> wait for the full reply -> execute all -> sleep -> repeat

Same model, prompt, image size, ASR and input primitives as Freefall. Only the
pipeline differs. It shares no optimization: no streaming, no speculation, no
newest-frame slot, no pre-encoding, no guard, no accessibility index, no
cancellation. A screenshot is taken when needed (GDI, like pyautogui), and every
step after an action is a fixed sleep.
"""

from __future__ import annotations

import asyncio

from .act import winput
from .act.commands import LineParser
from .config import TRADITIONAL, Config
from .core.telemetry import Telemetry, now
from .core.win import make_dpi_aware
from .hear.hearing import Hearing
from .hear.intent import IntentTracker
from .hear.sources import AudioSource, MicSource
from .perception.capture import MssSource
from .perception.observer import OnDemandCapture
from .task import Task
from .think.prompt import Prompt, build_user_text

POST_ACTION_SLEEP_S = 0.5  # a typical "let the UI update" delay in sequential agents
WATCH_POLL_S = 0.2  # while waiting for a condition, a sequential loop re-asks the model
MAX_POLLS = 120  # cost cap for one waiting task (about two minutes of polling)


class SequentialAgent:
    def __init__(self, cfg: Config, audio: AudioSource | None | bool = None, model=None, tel: Telemetry | None = None):
        self.cfg = cfg.with_(**TRADITIONAL)
        self.tel = tel or Telemetry()
        self._audio = audio
        self.model = model
        self.hearing: Hearing | None = None
        self.task: Task | None = None
        self._commits: asyncio.Queue = asyncio.Queue()
        self._loop_task: asyncio.Task | None = None
        self.stats = {"calls": 0, "dispatched": 0}

    @property
    def current_task(self):
        return self.task

    async def start(self) -> None:
        make_dpi_aware()
        loop = asyncio.get_running_loop()
        self.capture = OnDemandCapture(MssSource())
        self.intents = IntentTracker(self.tel)
        self.intents.subscribe(lambda st: self._commits.put_nowait(st) if st.status == "committed" else None)
        if self._audio is not False:
            src = self._audio if self._audio is not None else MicSource(self.cfg.mic_device)
            self.hearing = Hearing(src, self.cfg, self.tel, emit=lambda e: loop.call_soon_threadsafe(self.intents.handle, e))
            self.hearing.start()
        if self.model is None:
            from .agent import make_model

            self.model = make_model(self.cfg, self.tel)
        await self.model.warmup()
        self._loop_task = asyncio.create_task(self._run(), name="sequential")
        self.tel.instant("agent.ready", "main", mode="sequential")

    def say(self, text: str, t_last_voice: float | None = None) -> None:
        self.intents.inject(text, t_last_voice)

    async def wait_idle(self, timeout: float = 15.0) -> str:
        deadline = now() + timeout
        while now() < deadline:
            t = self.task
            if t is not None and not t.active:
                return t.status
            await asyncio.sleep(0.02)
        return "timeout"

    async def _run(self) -> None:
        while True:
            st = await self._commits.get()
            task = Task(instruction=st.text, intent_version=st.version, t_speech_end=st.t_last_voice, t_commit=st.t_commit or now())
            self.task = task
            self.tel.instant("task.start", "infer", task=task.id, text=st.text, injected=st.injected)
            try:
                await self._serve(task)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.tel.instant("model.error", "infer", err=repr(e)[:300])
                task.finish("failed")

    async def _serve(self, task: Task) -> None:
        steps = polls = 0  # polls (replies that only say "keep watching") do not count as steps
        while task.active and steps < self.cfg.max_steps and polls < MAX_POLLS:
            if not self._commits.empty():  # a newer instruction is waiting; abandon this one
                task.cancel()
                return
            task.calls += 1
            self.stats["calls"] += 1
            span = self.tel.begin("model.call", "infer", mode="sequential")
            t0 = now()
            frame = await asyncio.to_thread(self.capture.capture)
            jpeg, enc_s = await asyncio.to_thread(frame.jpeg, self.cfg.image_max_side, self.cfg.jpeg_quality)
            text = build_user_text(task.instruction, frame.width, frame.height, task.history)
            t_req = now()
            self.tel.instant("model.request", "infer", prep_ms=(t_req - t0) * 1000)
            reply = await self.model.complete(Prompt(image=jpeg, text=text))
            t_reply = now()
            parser = LineParser()
            cmds = parser.feed(reply) + parser.flush()
            span.end(total_ms=round((t_reply - t_req) * 1000, 1), capture_enc_ms=round((t_req - t0) * 1000, 1), n_cmds=len(cmds))
            terminal = None
            for c in cmds:
                if c.op in ("done", "wait", "watch"):
                    terminal = c.op
                    break
                if c.op == "say":
                    self.tel.instant("agent.say", "execute", text=c.text)
                    continue
                self._dispatch(task, c, frame)
                await asyncio.sleep(POST_ACTION_SLEEP_S)
            if terminal == "done":
                task.finish("done")
                self.tel.instant("task.done", "execute", task=task.id)
                return
            if terminal == "watch" and not any(c.op not in ("watch", "say") for c in cmds):
                polls += 1
                await asyncio.sleep(WATCH_POLL_S)
                continue
            steps += 1
        if task.active:
            task.finish("failed")
            self.tel.instant("task.failed", "infer", task=task.id, reason="max polls" if polls >= MAX_POLLS else "max steps")

    def _dispatch(self, task: Task, c, frame) -> None:
        x = y = None
        if c.x is not None and c.y is not None:
            x, y = c.target_px(frame.width, frame.height)
        t = now()
        if not self.cfg.dry_run:
            if c.op == "click":
                winput.click(x, y)
            elif c.op == "dclick":
                winput.click(x, y, double=True)
            elif c.op == "rclick":
                winput.click(x, y, button="right")
            elif c.op == "type":
                winput.type_text(c.text)
            elif c.op == "key":
                winput.key_combo(c.keys)
            elif c.op == "scroll":
                winput.scroll(c.amount, x, y)
        self.stats["dispatched"] += 1
        if task.first_dispatch_t is None:
            task.first_dispatch_t = t
        task.history.append(c.raw)
        self.tel.instant(
            "exec.dispatch",
            "execute",
            t=t,
            op=c.op,
            task=task.id,
            x=x,
            y=y,
            verdict="-",
            source="model",
            label=c.label,
            raw=c.raw,
            since_speech_end_ms=None if task.t_speech_end is None else (t - task.t_speech_end) * 1000,
        )

    async def stop(self, trace=None) -> None:
        if self._loop_task:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
        if self.hearing:
            self.hearing.stop()
        if trace:
            self.tel.export_chrome(trace)
        try:
            await self.model.aclose()
        except Exception:
            pass
