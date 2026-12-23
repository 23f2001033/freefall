"""The infer loop.

Level-triggered: anything that might matter (new words, end of turn, a stale target,
a watched region changing) just *pokes* the loop. On wake-up the loop looks at the
current state and decides what, if anything, deserves a model call. Bursts of
events therefore coalesce into one decision, which is backpressure for events,
the same way the frame slot is backpressure for pixels.

Model calls happen only for:
  * a committed instruction (or adopting a speculative call already in flight)
  * a stable partial transcript that looks actionable (speculation, at most one in flight)
  * a replan: the model said `wait`, or the executor found a target stale
  * a watched region changing (for "when X appears, do Y")
Idle screen + silent user = zero calls (Q4).
"""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..act.commands import Command, LineParser
from ..act.guard import region_changed
from ..core.slot import LatestSlot
from ..core.telemetry import Telemetry, now
from ..hear.asr import dangling, looks_actionable, normalize
from ..hear.intent import IntentState, IntentTracker
from ..perception.frame import Frame
from ..task import Task
from .prompt import Prompt, build_user_text

if TYPE_CHECKING:
    from ..act.executor import Executor
    from ..config import Config
    from ..perception.observer import Observer, OnDemandCapture

@dataclass(eq=False)
class Speculation:
    norm: str
    text: str
    t_start: float = field(default_factory=now)
    call_id: int = 0
    task: Task | None = None  # set when adopted
    buffer: list[Command] = field(default_factory=list)
    atask: asyncio.Task | None = None
    failed: bool = False


@dataclass(eq=False)
class Watch:
    task: Task
    frame: Frame
    rect: tuple[int, int, int, int] | None  # x0, y0, x1, y1 in px; None = whole screen
    t: float = field(default_factory=now)
    t_change: float | None = None  # when the region first changed (the call waits for the screen to settle)


WATCH_NOTE = ("(You asked to be called when the watched region changed, and it just did. If the condition in the instruction "
              "is now met, carry out the rest of the instruction. If it is not met yet, reply watch again; do not reply done.)")
DONE_NOTE = ("(You replied done, but no action of this instruction has been carried out yet. Look at the screenshot again. "
             "If the condition is met, write the commands that carry out the rest of the instruction now, then done. "
             "If it is not met yet, reply watch.)")


class Thinker:
    def __init__(
        self,
        cfg: Config,
        model,
        frames: LatestSlot[Frame],
        executor: Executor,
        intents: IntentTracker,
        tel: Telemetry,
        observer: Observer | None = None,
        on_demand: OnDemandCapture | None = None,
        index=None,
    ):
        self.cfg = cfg
        self.model = model
        self.frames = frames
        self.executor = executor
        self.intents = intents
        self.tel = tel
        self.observer = observer
        self.on_demand = on_demand
        self.index = index
        self.task: Task | None = None
        self.spec: Speculation | None = None
        self._calls: dict[int, tuple[object, asyncio.Task]] = {}
        self._ids = itertools.count(1)
        self._wake = asyncio.Event()
        self._seen_commit = -1
        self._replan: tuple[Task, str] | None = None
        self._watch: Watch | None = None
        self._watch_rect: dict[int, tuple[int, int, int, int] | None] = {}
        self._watch_calls: set[int] = set()  # calls started because a watch fired
        self._vetoes: dict[int, int] = {}  # task id -> early `done` replies refused
        self._task_utt: int = -1
        self.stats = {"calls": 0, "spec_started": 0, "spec_hit": 0, "spec_miss": 0, "spec_cancelled": 0, "fast_path": 0, "spec_skipped": 0}
        self._spec_skip: str | None = None

        intents.subscribe(lambda st: self.poke())
        executor.on_replan = self._on_replan
        executor.on_watch = self._on_watch
        executor.veto_done = self._veto_done
        executor.on_done = lambda task: self.poke()

    # wake-up sources
    def poke(self) -> None:
        self._wake.set()

    def on_screen(self, frame: Frame, significant: bool) -> None:
        if self._watch is not None and significant:
            asyncio.get_running_loop().call_later(0.06, self.poke)

    def _on_replan(self, task: Task, reason: str) -> None:
        if reason.startswith("stale"):
            # The plan is invalid: stop paying for the rest of its tokens.
            for cid, (h, at) in list(self._calls.items()):
                if h is task and not at.done():
                    at.cancel()
                    self.executor.kill_call(cid)
        self._replan = (task, reason)
        self.poke()

    def _on_watch(self, task: Task, cmd: Command) -> None:
        _, latest = self.frames.peek()
        frame = cmd.frame or latest
        rect = None
        if cmd.region is not None and frame is not None:
            y0, x0, y1, x1 = cmd.region
            rect = (int(x0 / 1000 * frame.width), int(y0 / 1000 * frame.height), int(x1 / 1000 * frame.width), int(y1 / 1000 * frame.height))
        if frame is not None:
            # Compare against the frame the model looked at, not the screen now. The model can take
            # seconds to answer; if the banner appeared meanwhile, the watch must fire at once rather
            # than wait for a change that has already happened. If this call already acted, its own
            # clicks changed the screen, so start from the latest frame instead.
            base = cmd.frame if (cmd.frame is not None and cmd.index_in_call == 0) else (latest or frame)
            self._watch = Watch(task=task, frame=base, rect=rect)
            self._watch_rect[task.id] = rect
            self.tel.instant("watch.armed", "infer", task=task.id, rect=rect, behind=bool(latest and base.seq != latest.seq))
        self.poke()

    def _veto_done(self, task: Task, cmd: Command) -> bool:
        """A call woken by a watch that answers `done` without acting broke the rule in WATCH_NOTE.

        Ending the task there would silently drop "…click dismiss". Keep watching instead."""
        if cmd.call_id not in self._watch_calls or cmd.index_in_call != 0 or task.calls >= self.cfg.max_steps:
            return False
        n = self._vetoes.get(task.id, 0)
        if n >= 2:  # asked twice already: accept it rather than loop
            return False
        self._vetoes[task.id] = n + 1
        # Usually the condition *is* met and the model stopped one step short ("the banner appeared,
        # done"). Ask once more, saying exactly what was wrong; it answers with the action or a watch.
        self.tel.instant("watch.done_refused", "infer", task=task.id, call=cmd.call_id)
        self._start_call(task, mode="watch", note=DONE_NOTE)
        return True

    # the loop
    async def run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            try:
                self._step()
            except Exception as e:
                self.tel.instant("infer.error", "infer", err=repr(e))

    def _step(self) -> None:
        st = self.intents.state
        t = now()
        task = self.task
        loop = asyncio.get_running_loop()

        # Barge-in: the user speaks over a running task -> hold execution until we know what they mean.
        talking = st.status == "voice" or (st.status in ("speaking", "paused") and st.utt_id != self._task_utt)
        if talking and task is not None and task.active:
            if not self.executor.held:
                self.executor.hold()
                self.tel.instant("barge_in", "infer", task=task.id)

        # Speculation on stable partials. A settled partial (decoded at a pause: all the
        # words there are unless speech resumes) needs no stability wait. Obviously
        # unfinished text ("click the", "when the banner appears,") is never worth a call.
        if self.cfg.speculate and st.status in ("speaking", "paused") and st.text:
            cur = self.spec.norm if self.spec else None
            if st.norm != cur:
                age = t - st.t_update
                stable_s = 0.0 if st.settled else self.cfg.spec_stable_ms / 1000
                if age >= stable_s and looks_actionable(st.norm) and not dangling(st.text) and st.norm != self._spec_skip:
                    # Speculation is optional: it only spends request slots that are spare, so it
                    # can never make a real call wait for quota.
                    slot = getattr(self.model, "optional_slot", None)
                    if slot is None or slot(self.cfg.spec_reserve):
                        self._start_spec(st)
                    else:
                        self._spec_skip = st.norm
                        self.stats["spec_skipped"] += 1
                        self._cancel_spec("superseded by newer partial")
                        self.tel.instant("spec.skipped", "infer", why="request budget", text=st.text)
                elif age < stable_s:
                    loop.call_later(stable_s - age + 0.003, self.poke)

        # End of turn (consumed as an event, so a quick follow-up "voice" state cannot hide it).
        lc = self.intents.last_commit
        if lc is not None and lc.version != self._seen_commit:
            self._seen_commit = lc.version
            self._commit(lc)
            return

        if st.status == "idle" and self.executor.held:
            self.executor.release()  # the "barge-in" was noise

        task = self.task
        # Replan requests (model said wait / target went stale / no terminal command).
        if self._replan is not None:
            rtask, reason = self._replan
            if rtask is not task or not rtask.active:
                self._replan = None
            elif not self._task_call_running(rtask):
                self._replan = None
                if rtask.calls >= self.cfg.max_steps:
                    rtask.finish("failed")
                    self.tel.instant("task.failed", "infer", task=rtask.id, reason="max steps")
                else:
                    self._start_call(rtask, mode="replan", note=f"(Re-check after: {reason}.)")

        # Watched region changed?
        w = self._watch
        if w is not None:
            if w.task is not task or not w.task.active:
                self._watch = None
            else:
                _, latest = self.frames.peek()
                if latest is not None and latest.seq != w.frame.seq and w.t_change is None:
                    r = w.rect or (0, 0, latest.width, latest.height)
                    if region_changed(w.frame, latest, *r):
                        w.t_change = now()
                        self.tel.instant("watch.changed", "infer", task=w.task.id)
                if w.t_change is not None and latest is not None:
                    # Let the change finish drawing before the model looks (a banner mid-paint, a page
                    # half loaded): wait until the screen is quiet for settle_ms, at most 400 ms.
                    quiet = now() - latest.t >= self.cfg.settle_ms / 1000
                    if quiet or now() - w.t_change >= 0.4:
                        self._watch = None
                        self.tel.instant("watch.fired", "infer", task=w.task.id)
                        self._start_call(w.task, mode="watch", note=WATCH_NOTE)
                    else:
                        asyncio.get_running_loop().call_later(0.05, self.poke)

    # commit / speculation
    def _context_for(self, prev: Task | None) -> str:
        if prev is None:
            return ""
        recent = prev.active or (prev.done_t is not None and now() - prev.done_t < 20)
        if not recent:
            return ""
        done = "; ".join(prev.history[-4:]) or "nothing yet"
        return f'Previous instruction: "{prev.instruction}" (actions so far: {done}). The new instruction may correct or continue it.'

    def _commit(self, st: IntentState) -> None:
        text = st.text.strip()
        prev = self.task
        # Utterance stitching: "click the…" [pause] "…archive button" arrives as two commits.
        # If the previous task has not acted yet, the new words continue it rather than replace it.
        if (
            prev is not None
            and prev.active
            and prev.first_dispatch_t is None
            and not st.injected
            and now() - prev.t_commit < self.cfg.stitch_window_ms / 1000
        ):
            self.tel.instant("intent.stitched", "infer", prev=prev.instruction, new=text)
            text = f"{prev.instruction} {text}"
            prev_ctx = prev.context
            prev.cancel()
            prev = None
            context = prev_ctx
        else:
            context = self._context_for(prev)
        if prev is not None and prev.active:
            prev.cancel()
            self.tel.instant("task.superseded", "infer", task=prev.id)
        self._cancel_task_calls()
        self.executor.flush()
        self._replan = None
        self._watch = None
        task = Task(instruction=text, intent_version=st.version, t_speech_end=st.t_last_voice, t_commit=st.t_commit or now(), context=context)
        self.task = task
        self._task_utt = st.utt_id
        self.executor.current_task = task
        self.executor.release()
        self.tel.instant("task.start", "infer", task=task.id, text=text, injected=st.injected)

        if self.cfg.fast_path and self.index is not None:
            cmd = self.index.fast_match(text)
            if cmd is not None:
                self.stats["fast_path"] += 1
                self._cancel_spec("fast path")
                cmd.task = task
                cmd.source = "fast_path"
                self.tel.instant("fast_path.hit", "infer", task=task.id, label=cmd.label)
                self.executor.submit(cmd)
                self.executor.submit(Command(op="done", raw="done", task=task, source="fast_path"))
                return

        sp, self.spec = self.spec, None
        if sp is not None and sp.norm == normalize(text) and not sp.failed and sp.atask is not None:
            sp.task = task
            task.calls += 1
            for c in sp.buffer:
                c.task = task
                self.executor.submit(c)
            sp.buffer.clear()
            self.stats["spec_hit"] += 1
            self._calls[sp.call_id] = (task, sp.atask)
            self.tel.instant("spec.hit", "infer", task=task.id, call=sp.call_id, head_start_ms=(now() - sp.t_start) * 1000)
            return
        if sp is not None:
            self.stats["spec_miss"] += 1
            self.tel.instant("spec.miss", "infer", spec=sp.norm, final=normalize(text))
            self._kill(sp)
        self._start_call(task, mode="new")

    def _start_spec(self, st: IntentState) -> None:
        self._cancel_spec("superseded by newer partial")
        sp = Speculation(norm=st.norm, text=st.text)
        sp.call_id = next(self._ids)
        context = self._context_for(self.task)
        sp.atask = asyncio.create_task(self._run_call(sp, sp.call_id, st.text, context, [], "spec", ""))
        self.spec = sp
        self.stats["spec_started"] += 1
        self.tel.instant("spec.start", "infer", call=sp.call_id, text=st.text)

    def _cancel_spec(self, why: str) -> None:
        if self.spec is not None:
            self.stats["spec_cancelled"] += 1
            self.tel.instant("spec.cancel", "infer", call=self.spec.call_id, why=why)
            self._kill(self.spec)
            self.spec = None

    def _kill(self, sp: Speculation) -> None:
        if sp.atask is not None and not sp.atask.done():
            sp.atask.cancel()

    def _start_call(self, task: Task, mode: str, note: str = "") -> None:
        call_id = next(self._ids)
        if mode == "watch":
            self._watch_calls.add(call_id)
        task.calls += 1
        at = asyncio.create_task(self._run_call(task, call_id, task.instruction, task.context, list(task.history), mode, note))
        self._calls[call_id] = (task, at)

    def _task_call_running(self, task: Task) -> bool:
        return any(h is task and not at.done() for h, at in self._calls.values())

    def _cancel_task_calls(self) -> None:
        for cid, (_, at) in list(self._calls.items()):
            if not at.done():
                at.cancel()
                self.executor.kill_call(cid)
        self._calls.clear()

    # one model call
    async def _get_frame(self) -> Frame:
        if self.on_demand is not None:
            return await asyncio.to_thread(self.on_demand.capture)
        _, frame = self.frames.take()
        if frame is None:
            _, frame = await self.frames.wait_newer(0, timeout=2.0)
        assert frame is not None, "no frame available"
        return frame

    async def _run_call(self, holder, call_id: int, instruction: str, context: str, history: list[str], mode: str, note: str) -> None:
        self.stats["calls"] += 1
        span = self.tel.begin("model.call", "infer", call=call_id, mode=mode)
        t0 = now()
        ttft = first_cmd = None
        n = 0
        try:
            frame = await self._get_frame()
            enc = (self.cfg.image_max_side, self.cfg.jpeg_quality)
            if frame.has_jpeg(*enc):  # pre-encoded when the screen settled
                jpeg, enc_s = frame.jpeg(*enc)
            else:
                jpeg, enc_s = await asyncio.to_thread(frame.jpeg, *enc)
            snapshot = self.index.latest() if (self.cfg.uia_index and self.index is not None) else None
            elements = snapshot.prompt_text(frame.width, frame.height) if snapshot is not None else ""
            text = build_user_text(instruction, frame.width, frame.height, history, context, elements, note)
            prompt = Prompt(image=jpeg, text=text)
            span.args.update(frame=frame.seq, frame_age_ms=round((now() - frame.t) * 1000, 1), enc_ms=round(enc_s * 1000, 1), jpeg_kb=len(jpeg) // 1024)
            t_req = now()
            self.tel.instant("model.request", "infer", call=call_id, mode=mode, prep_ms=(t_req - t0) * 1000)
            parser = LineParser()

            def emit(cmds: list[Command]) -> None:
                nonlocal n, first_cmd
                for c in cmds:
                    c.call_id, c.index_in_call, c.frame, c.screen_index, c.t_parsed = call_id, n, frame, snapshot, now()
                    if first_cmd is None:
                        first_cmd = c.t_parsed
                        self.tel.instant("model.first_command", "infer", call=call_id, ms=(first_cmd - t_req) * 1000, raw=c.raw)
                    n += 1
                    self._route(holder, c)

            if self.cfg.streaming:
                prepaid = mode == "spec" and hasattr(self.model, "optional_slot")  # slot claimed when it started
                async for delta in self.model.stream(prompt, prepaid=prepaid):
                    if ttft is None:
                        ttft = now()
                        self.tel.instant("model.first_token", "infer", call=call_id, ms=(ttft - t_req) * 1000)
                    emit(parser.feed(delta))
                emit(parser.flush())
            else:
                reply = await self.model.complete(prompt)
                ttft = now()
                emit(parser.feed(reply))
                emit(parser.flush())
            span.end(
                ttft_ms=None if ttft is None else round((ttft - t_req) * 1000, 1),
                first_cmd_ms=None if first_cmd is None else round((first_cmd - t_req) * 1000, 1),
                total_ms=round((now() - t_req) * 1000, 1),
                n_cmds=n,
                rejected=len(parser.rejected),
            )
            if parser.rejected:
                self.tel.instant("model.rejected_lines", "infer", call=call_id, lines=" | ".join(parser.rejected[:3]))
        except asyncio.CancelledError:
            span.end(cancelled=True)
            self.poke()
            raise
        except Exception as e:
            span.end(error=repr(e)[:200])
            self.tel.instant("model.error", "infer", call=call_id, err=repr(e)[:300])
            if isinstance(holder, Speculation):
                holder.failed = True
                return
            if isinstance(holder, Task) and holder.active:
                await asyncio.sleep(0.3)
                if holder.calls < self.cfg.max_steps and holder is self.task:
                    self._replan = (holder, "model error")
                    self.poke()
                else:
                    holder.finish("failed")
            return
        self._route(holder, Command(op="_end", raw="_end", call_id=call_id))
        self.poke()  # a finished call may unblock a deferred replan

    def _route(self, holder, cmd: Command) -> None:
        if isinstance(holder, Speculation):
            if holder.task is None:
                holder.buffer.append(cmd)
                return
            cmd.task = holder.task
        else:
            cmd.task = holder
        self.executor.submit(cmd)
