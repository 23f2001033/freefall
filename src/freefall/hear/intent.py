"""Versioned intent (Q3: the user changes the instruction mid-sentence).

Every change of wording bumps `version`. A model call or a command planned on an
older version is discarded or held. Inference may start *speculatively* on a
partial, but nothing it produces runs until the turn is committed and the
committed words match the words it speculated on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from ..core.telemetry import Telemetry, now
from .asr import normalize
from .hearing import HearingEvent


@dataclass(frozen=True)
class IntentState:
    utt_id: int = 0
    text: str = ""
    status: str = "idle"  # idle | voice | speaking | paused | committed
    version: int = 0
    t_update: float = 0.0
    t_last_voice: float | None = None
    t_commit: float | None = None
    p_turn: float | None = None
    injected: bool = False  # typed instruction (no speech)
    settled: bool = False  # the text covers all speech so far (decoded at a pause): no need to wait for it to stabilize

    @property
    def norm(self) -> str:
        return normalize(self.text)


class IntentTracker:
    def __init__(self, tel: Telemetry):
        self.tel = tel
        self.state = IntentState()
        self.last_commit: IntentState | None = None  # commits are events: never lost to a later state change
        self._listeners: list[Callable[[IntentState], None]] = []

    def subscribe(self, cb: Callable[[IntentState], None]) -> None:
        self._listeners.append(cb)

    def _set(self, st: IntentState) -> None:
        self.state = st
        if st.status == "committed":
            self.last_commit = st
        for cb in self._listeners:
            cb(st)

    def handle(self, e: HearingEvent) -> None:
        """Called on the event loop thread (marshalled from the hearing thread)."""
        s = self.state
        t = now()
        if e.kind == "voice":
            if s.status in ("idle", "committed"):
                self._set(replace(s, status="voice", t_update=t))
            return
        if e.kind == "noise":
            if s.status == "voice":
                self._set(replace(s, status="idle", t_update=t))
            return
        if e.kind == "start":
            self._set(IntentState(utt_id=e.utt_id, status="speaking", version=s.version + 1, t_update=t))
        elif e.kind == "partial":
            if e.utt_id != s.utt_id:
                return
            changed = normalize(e.text) != s.norm
            self._set(
                replace(
                    s,
                    text=e.text,
                    version=s.version + (1 if changed else 0),
                    t_update=t if changed else s.t_update,
                    t_last_voice=e.t_last_voice,
                    p_turn=e.p_turn,
                    settled=e.settled,
                )
            )
            if changed:
                self.tel.instant("intent.partial", "listen", v=self.state.version, text=e.text)
        elif e.kind == "pause":
            if e.utt_id == s.utt_id:
                self._set(replace(s, status="paused", t_last_voice=e.t_last_voice))
        elif e.kind == "resume":
            if e.utt_id == s.utt_id:
                self._set(replace(s, status="speaking", settled=False))
        elif e.kind == "commit":
            st = replace(
                s,
                utt_id=e.utt_id,
                text=e.text,
                status="committed",
                version=s.version + 1,
                t_update=t,
                t_last_voice=e.t_last_voice,
                t_commit=t,
                p_turn=e.p_turn,
            )
            self.tel.instant("intent.commit", "listen", v=st.version, text=e.text, p=e.p_turn, t_voice=e.t_last_voice)
            self._set(st)
        elif e.kind == "discard":
            if e.utt_id == s.utt_id:
                self._set(replace(s, status="idle", version=s.version + 1, t_update=t))

    def inject(self, text: str, t_last_voice: float | None = None) -> None:
        """A typed instruction: commits immediately, as if spoken."""
        s = self.state
        t = now()
        st = IntentState(
            utt_id=s.utt_id + 1,
            text=text,
            status="committed",
            version=s.version + 1,
            t_update=t,
            t_last_voice=t if t_last_voice is None else t_last_voice,
            t_commit=t,
            injected=True,
        )
        self.tel.instant("intent.commit", "listen", v=st.version, text=text, injected=True, t_voice=st.t_last_voice)
        self._set(st)
