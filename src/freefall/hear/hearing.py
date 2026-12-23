"""The listen loop: microphone -> VAD -> partial transcripts -> end-of-turn -> commit.

Runs in its own thread, so audio processing never waits on the event loop.

    IDLE ──voice──► SPEAKING ──silence ≥ 64 ms──► PAUSED ──Smart Turn says done──► COMMIT
                       ▲                             │
                       └────────── voice ────────────┘   (a pause inside a sentence)

* Partials: the utterance is re-decoded every `partial_every_ms` while speaking.
  Each new wording is emitted, so inference can speculate and the HUD can show it.
* At a pause, the final decode and the Smart Turn check run in parallel (ORT
  releases the GIL). The transcript is therefore ready the moment the turn is
  declared complete.
* `fixed` endpointing (the traditional baseline) waits `fixed_silence_ms` of
  silence, then transcribes.
"""

from __future__ import annotations

import re
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..config import MODELS_DIR, Config
from ..core.telemetry import Telemetry, now
from .asr import _ACTION_WORDS, Transcriber, looks_actionable, normalize
from .sources import SR, AudioSource
from .turn import SmartTurn
from .vad import WINDOW, SileroVad

_DANGLING = re.compile(
    r"\b(the|a|an|to|and|or|on|in|of|for|with|at|my|your|this|that|these|those|click|open|type|press|select|"
    r"choose|go|no|wait|um|uh|er|then|but|is|into|onto|from|like|please|so)$"
)


_CONDITION = re.compile(r"^(when|whenever|if|once|after|before|until|as soon as|while|in case)\b")


def dangling(text: str) -> bool:
    """Text-side turn check: is the utterance obviously unfinished? Any of:

    * it ends in a function word: "click the…"
    * it ends in a comma, colon or dash: "when the banner appears,"
      (the ASR punctuates, and a speaker's pause at a comma sounds final to an audio model)
    * it is only a condition so far: "when the update banner appears", with no command after it
    """
    if text.rstrip().endswith((",", ";", ":", "-", "\u2013", "\u2014", "\u2026")):
        return True
    norm = normalize(text)
    if _DANGLING.search(norm):
        return True
    m = _CONDITION.match(norm)
    return bool(m) and not _ACTION_WORDS.search(norm[m.end():])


PREROLL_S = 0.3
PAUSE_WINDOWS = 2  # 2 x 32 ms of non-speech -> pause
MIN_SPEECH_WINDOWS = 3  # ignore clicks/coughs shorter than ~96 ms


@dataclass
class HearingEvent:
    kind: str  # voice | noise | start | partial | pause | resume | commit | discard
    utt_id: int
    t: float
    text: str = ""
    t_last_voice: float | None = None
    p_turn: float | None = None
    final: bool = False


class Hearing:
    def __init__(self, source: AudioSource, cfg: Config, tel: Telemetry, emit: Callable[[HearingEvent], None]):
        self.src = source
        self.cfg = cfg
        self.tel = tel
        self.emit = emit
        self.vad = SileroVad(str(MODELS_DIR / "silero_vad_v5.onnx"), threshold=cfg.vad_threshold)
        self.turn = SmartTurn(str(MODELS_DIR / "smart-turn-v3.2-cpu.onnx")) if cfg.endpointing == "smart_turn" else None
        self.asr = Transcriber()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hear-work")
        self.partial_every = 0.25
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="listen", daemon=True)
        self.muted = threading.Event()  # set: ignore audio (e.g. while the benchmark resets)
        self._utt_id = 0

    def start(self) -> None:
        self.src.start()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.src.stop()
        self._thread.join(timeout=2)
        self.pool.shutdown(wait=False, cancel_futures=True)

    # main loop
    def _run(self) -> None:
        ring: deque[np.ndarray] = deque(maxlen=int(PREROLL_S * SR / 320) + 1)
        utt: list[np.ndarray] = []
        state = "idle"
        voiced_run = 0
        unvoiced_run = 0
        last_voice_t = 0.0
        last_partial_t = 0.0
        last_text = ""
        pause_checked = 0  # how many end-of-turn checks done in this pause
        voice_flagged = False
        vad_samples = 0  # samples fed to VAD so far (to timestamp windows)
        block_end_t = 0.0

        def audio() -> np.ndarray:
            return np.concatenate(utt) if utt else np.zeros(0, np.float32)

        def ev(kind: str, **kw) -> None:
            e = HearingEvent(kind=kind, utt_id=self._utt_id, t=now(), **kw)
            self.tel.instant(f"hear.{kind}", "listen", utt=self._utt_id, text=e.text, p=e.p_turn)
            self.emit(e)

        while not self._stop.is_set():
            item = self.src.read(timeout=0.1)
            if item is None:
                continue
            t_block, block = item
            if self.muted.is_set():
                state, utt, voiced_run, unvoiced_run = "idle", [], 0, 0
                ring.clear()
                self.vad.reset()
                vad_samples = 0
                continue
            block_end_t = t_block
            probs = self.vad.process(block)
            # The newest VAD window ends at the end of this block; earlier windows end 32 ms apart.
            n_win = len(probs)
            for i, p in enumerate(probs):
                win_end_t = block_end_t - (n_win - 1 - i) * WINDOW / SR
                if p >= self.vad.threshold:
                    voiced_run += 1
                    unvoiced_run = 0
                    last_voice_t = win_end_t
                elif p < self.vad.neg_threshold:
                    unvoiced_run += 1
                    if unvoiced_run >= PAUSE_WINDOWS:
                        voiced_run = 0
            vad_samples += len(block)

            if state == "idle":
                ring.append(block)
                if voiced_run >= 1 and not voice_flagged:
                    voice_flagged = True
                    ev("voice")  # first 32 ms of voice: lets a running task hold immediately (barge-in)
                elif voiced_run == 0 and voice_flagged and unvoiced_run >= PAUSE_WINDOWS:
                    voice_flagged = False
                    ev("noise")  # it was a click/cough, not speech
                if voiced_run >= MIN_SPEECH_WINDOWS:
                    voice_flagged = False
                    self._utt_id += 1
                    utt = list(ring)
                    state, last_text, last_partial_t, pause_checked = "speaking", "", now(), 0
                    ev("start")
                continue

            utt.append(block)
            t = now()
            if state == "speaking":
                if unvoiced_run >= PAUSE_WINDOWS:
                    state, pause_checked = "paused", 0
                    ev("pause", t_last_voice=last_voice_t)
                elif t - last_partial_t >= self.partial_every:
                    last_partial_t = t
                    text = self.asr.transcribe(audio())
                    if normalize(text) != normalize(last_text):
                        last_text = text
                        ev("partial", text=text, t_last_voice=last_voice_t)
                    continue
            if state == "paused":
                if unvoiced_run == 0 and voiced_run > 0:
                    state = "speaking"
                    ev("resume")
                    continue
                silence = t - last_voice_t
                commit = None
                if self.cfg.endpointing == "fixed":
                    if silence >= self.cfg.fixed_silence_ms / 1000:
                        text = self.asr.transcribe(audio())
                        commit = (text, None)
                else:
                    first_check = pause_checked == 0 and silence >= self.cfg.turn_check_ms / 1000
                    second_check = pause_checked == 1 and silence >= 0.45
                    if first_check or second_check:
                        pause_checked += 1
                        a = audio()
                        f_text = self.pool.submit(self.asr.transcribe, a)
                        f_turn = self.pool.submit(self.turn.probability, a)
                        text, p = f_text.result(), f_turn.result()
                        self.tel.instant("hear.turn_check", "listen", p=p, silence_ms=silence * 1000, text=text)
                        # Commit only if the audio model says "done" AND the words don't dangle.
                        # A dangling transcript waits for more speech or for max_silence.
                        complete_words = not dangling(text) and looks_actionable(normalize(text))
                        if (p >= self.cfg.turn_threshold or (pause_checked == 2 and complete_words)) and not dangling(text):
                            commit = (text, p)
                        elif normalize(text) != normalize(last_text):
                            last_text = text
                            ev("partial", text=text, t_last_voice=last_voice_t, p_turn=p)
                    elif silence >= self.cfg.max_silence_ms / 1000:
                        commit = (self.asr.transcribe(audio()), None)
                if commit is not None:
                    text, p = commit
                    if text and not self._voice_pending():
                        ev("commit", text=text, t_last_voice=last_voice_t, p_turn=p, final=True)
                    elif not text:
                        ev("discard")
                    else:
                        state = "speaking"
                        ev("resume")
                        continue
                    state, utt, voiced_run, unvoiced_run = "idle", [], 0, 0
                    ring.clear()

    def _voice_pending(self) -> bool:
        """Did speech resume in audio that arrived while we were deciding? (cheap peek, no consume)"""
        q = getattr(self.src, "_q", None)
        if q is None:
            return False
        try:
            pending = list(q.queue)[-6:]
        except Exception:
            return False
        if not pending:
            return False
        rms = float(np.sqrt(np.mean(np.concatenate([b for _, b in pending]) ** 2)))
        return rms > 0.02
