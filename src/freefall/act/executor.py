"""The execute loop.

Commands arrive the moment their line is complete, tagged with the task, the
model call and the exact frame they were planned on. Before anything touches the
OS, the executor checks:

1. Is the command's task still the current one? A newer instruction supersedes
   the old plan, so its commands are dropped (Q3).
2. Is the executor held? While the user is speaking over a running task
   (barge-in), nothing executes until the new utterance resolves.
3. Did an earlier action change the screen after this command was planned? If
   so, wait for the screen to settle, then verify.
4. Is the target still where the model saw it? The guard either confirms it,
   follows it, or declares it stale (Q2).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..core.slot import LatestSlot
from ..core.telemetry import Telemetry, now
from ..perception.change import tiles_for_rect
from ..perception.frame import Frame
from . import winput
from .commands import Command
from .guard import TargetGuard

if TYPE_CHECKING:
    from ..config import Config
    from ..perception.observer import Observer
    from ..task import Task


class Executor:
    def __init__(
        self,
        cfg: Config,
        frames: LatestSlot[Frame],
        tel: Telemetry,
        observer: Observer | None = None,
        guard: TargetGuard | None = None,
        resolver=None,  # accessibility index: async resolve(snapshot, element_id) -> (x, y) | None
    ):
        self.cfg = cfg
        self.frames = frames
        self.tel = tel
        self.observer = observer
        self.guard = guard if cfg.guard else None
        self.resolver = resolver
        self.queue: asyncio.Queue[Command] = asyncio.Queue()
        self.current_task: Task | None = None
        self._running = asyncio.Event()
        self._running.set()
        self.last_action_t = 0.0
        self._dead_calls: set[int] = set()
        # callbacks into the thinker
        self.on_replan: Callable[[Task, str], None] = lambda task, reason: None
        self.on_watch: Callable[[Task, Command], None] = lambda task, cmd: None
        self.on_done: Callable[[Task], None] = lambda task: None
        self.veto_done: Callable[[Task, Command], bool] = lambda task, cmd: False
        self.on_say: Callable[[Task, str], None] = lambda task, text: None
        self.stats = {"dispatched": 0, "dropped_superseded": 0, "dropped_stale": 0, "relocated": 0, "guard_same": 0}

    # control surface used by the thinker
    def submit(self, cmd: Command) -> None:
        self.queue.put_nowait(cmd)

    def flush(self) -> int:
        n = 0
        while not self.queue.empty():
            self.queue.get_nowait()
            n += 1
        if n:
            self.tel.instant("exec.flush", "execute", n=n)
        return n

    def hold(self) -> None:
        if self._running.is_set():
            self._running.clear()
            self.tel.instant("exec.hold", "execute")

    def release(self) -> None:
        if not self._running.is_set():
            self._running.set()
            self.tel.instant("exec.release", "execute")

    @property
    def held(self) -> bool:
        return not self._running.is_set()

    def kill_call(self, call_id: int) -> None:
        self._dead_calls.add(call_id)

    # the loop
    async def run(self) -> None:
        while True:
            cmd = await self.queue.get()
            await self._running.wait()
            task = cmd.task
            if task is None or task is not self.current_task or not task.active:
                self._drop(cmd, "superseded")
                continue
            if cmd.call_id in self._dead_calls and cmd.op != "_end":
                self._drop(cmd, "plan invalidated")
                continue
            try:
                await self._handle(task, cmd)
            except Exception as e:  # never let one bad command kill the loop
                self.tel.instant("exec.error", "execute", op=cmd.op, err=repr(e))

    async def _handle(self, task: Task, cmd: Command) -> None:
        op = cmd.op
        if op == "_end":  # synthetic marker: the model call finished
            if cmd.call_id not in task.resolved_calls and cmd.call_id not in self._dead_calls:
                # The model stopped without wait/watch/done. Look again once the screen settles.
                await self.wait_effect(self.last_action_t)
                if task.active and task is self.current_task:
                    self.on_replan(task, "no terminal command")
            return
        if op == "done":
            task.resolved_calls.add(cmd.call_id)
            if self.veto_done(task, cmd):
                return
            task.finish("done")
            self.tel.instant("task.done", "execute", task=task.id)
            self.on_done(task)
            return
        if op == "wait":
            task.resolved_calls.add(cmd.call_id)
            await self.wait_effect(self.last_action_t)
            if task.active and task is self.current_task:
                self.on_replan(task, "wait")
            return
        if op == "watch":
            task.resolved_calls.add(cmd.call_id)
            self.on_watch(task, cmd)
            return
        if op == "say":
            self.tel.instant("agent.say", "execute", text=cmd.text)
            self.on_say(task, cmd.text)
            return
        await self._act(task, cmd)

    async def _grace(self, task: Task) -> bool:
        """Never fire the first action less than `act_grace_ms` after the last spoken word.

        If end-of-turn was declared too early ("click the red one… no, the blue one"),
        the user is still talking inside this window. The barge-in hold then stops us
        from acting on half a sentence. It costs nothing whenever the model takes
        longer than the grace window, which is almost always.
        """
        if task.first_dispatch_t is None and task.t_speech_end is not None and self.cfg.act_grace_ms > 0:
            wait = task.t_speech_end + self.cfg.act_grace_ms / 1000 - now()
            if wait > 0:
                self.tel.instant("exec.grace", "execute", ms=wait * 1000)
                await asyncio.sleep(wait)
        await self._running.wait()
        return task is self.current_task and task.active

    async def _act(self, task: Task, cmd: Command) -> None:
        if not await self._grace(task):
            return self._drop(cmd, "superseded")
        x = y = None
        verdict = "-"
        if cmd.is_pointer:
            if cmd.element is not None:
                pos = None
                if self.resolver is not None and cmd.screen_index is not None:
                    pos = await self.resolver(cmd.screen_index, cmd.element)
                if pos is None:
                    return self._stale(task, cmd, "element gone")
                x, y = pos
                verdict = "element"
            else:
                frame = cmd.frame
                assert frame is not None
                x, y = cmd.target_px(frame.width, frame.height)
                if self.guard is not None and self.observer is not None:
                    if self.last_action_t > frame.t:
                        # An earlier action in this plan changed the screen after the frame was captured.
                        await self.wait_effect(self.last_action_t)
                    else:
                        await self._await_target_quiet(x, y)
                    _, latest = self.frames.peek()
                    if latest is not None:
                        with self.tel.span("guard", "execute", call=cmd.call_id) as sp:
                            res = self.guard.check(frame, latest, x, y)
                            sp.args.update(verdict=res.verdict, score=round(res.score, 3), mad=round(res.mad, 1), reason=res.reason)
                        if res.verdict == "stale":
                            return self._stale(task, cmd, res.reason)
                        if res.verdict == "relocated":
                            self.stats["relocated"] += 1
                            self.tel.instant("guard.relocated", "execute", dx=res.x - x, dy=res.y - y, score=res.score)
                        else:
                            self.stats["guard_same"] += 1
                        x, y, verdict = res.x, res.y, res.verdict
                elif self.last_action_t > frame.t and self.cfg.post_action_quiet_ms:
                    await self.wait_effect(self.last_action_t)
        elif cmd.op == "scroll" and cmd.frame is not None and cmd.x is not None:
            x, y = cmd.target_px(cmd.frame.width, cmd.frame.height)

        t = now()
        if not self.cfg.dry_run:
            if cmd.op == "click":
                winput.click(x, y)
            elif cmd.op == "dclick":
                winput.click(x, y, double=True)
            elif cmd.op == "rclick":
                winput.click(x, y, button="right")
            elif cmd.op == "type":
                winput.type_text(cmd.text)
            elif cmd.op == "key":
                winput.key_combo(cmd.keys)
            elif cmd.op == "scroll":
                winput.scroll(cmd.amount, x, y)
        self.stats["dispatched"] += 1
        if task.first_dispatch_t is None:
            task.first_dispatch_t = t
        task.history.append(cmd.raw)
        if cmd.changes_screen:
            self.last_action_t = t
        self.tel.instant(
            "exec.dispatch",
            "execute",
            t=t,
            op=cmd.op,
            task=task.id,
            call=cmd.call_id,
            x=x,
            y=y,
            verdict=verdict,
            source=cmd.source,
            label=cmd.label,
            raw=cmd.raw,
            since_speech_end_ms=None if task.t_speech_end is None else (t - task.t_speech_end) * 1000,
        )

    def _stale(self, task: Task, cmd: Command, reason: str) -> None:
        self.stats["dropped_stale"] += 1
        self._dead_calls.add(cmd.call_id)
        self.tel.instant("exec.stale", "execute", op=cmd.op, call=cmd.call_id, reason=reason, raw=cmd.raw)
        self.on_replan(task, f"stale: {reason}")

    def _drop(self, cmd: Command, reason: str) -> None:
        if reason == "superseded":
            self.stats["dropped_superseded"] += 1
        self.tel.instant("exec.drop", "execute", op=cmd.op, call=cmd.call_id, reason=reason)

    async def _await_target_quiet(self, x: int, y: int, max_wait: float = 0.4) -> None:
        """If the area around the target is animating right now, give it a moment to settle."""
        obs = self.observer
        if obs is None:
            return
        deadline = now() + max_wait
        while now() < deadline and obs.quiet_for() < obs.settle_s:
            _, latest = self.frames.peek()
            if latest is None:
                return
            near = tiles_for_rect(latest.dirty, latest.width, latest.height, x - 80, y - 40, x + 80, y + 40)
            if not near.any():
                return
            await asyncio.sleep(0.01)

    async def wait_effect(self, t_action: float) -> str:
        """Wait for the visible effect of an action to finish.

        Returns 'settled' (it changed, then stopped changing), 'no_change' (nothing
        changed within post_action_quiet_ms) or 'timeout'.
        """
        if t_action <= 0:
            return "no_change"
        obs = self.observer
        if obs is None:  # a sequential loop simply sleeps
            remaining = t_action + self.cfg.post_action_quiet_ms / 1000 - now()
            if remaining > 0:
                await asyncio.sleep(remaining)
            return "slept"
        quiet = self.cfg.post_action_quiet_ms / 1000
        deadline = t_action + self.cfg.effect_timeout_ms / 1000
        while True:
            t = now()
            if obs.last_change_t > t_action:
                if t - obs.last_change_t >= obs.settle_s:
                    return "settled"
            elif t - t_action >= quiet:
                return "no_change"
            if t >= deadline:
                return "timeout"
            await asyncio.sleep(0.008)
