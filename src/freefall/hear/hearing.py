"""The listen loop: microphone -> VAD -> partial transcripts -> end-of-turn -> commit.

Runs in its own thread, so audio processing never waits on the event loop.

    IDLE ──voice──► SPEAKING ──silence ≥ 64 ms──► PAUSED ──Smart Turn says done──► COMMIT
                       ▲                             │
                       └────────── voice ────────────┘   (a pause inside a sentence)

* Partials: the utterance is re-decoded every 250 ms while speaking, on a worker
  thread, so VAD keeps up with the audio while a decode runs. Each new wording is
  emitted, so inference can speculate and the HUD can show it.
* The moment a pause starts (64 ms of silence), everything said so far is decoded.
  That transcript is "settled": it is all the words there are unless speech
  resumes. It is emitted at once, so speculation can start on the final words
  before the turn is even judged, and the turn checks reuse it instead of
  re-decoding silence (a re-decode can hallucinate a word into a half-sentence).
* At 100 ms of silence, Smart Turn judges the audio. Its result plus the text gate
  decides the commit. A second check at 450 ms, then a forced commit at max_silence.
* All ASR work runs on one worker thread (the recognizer is never used
  concurrently); Smart Turn has its own, so the two overlap.
* `fixed` endpointing (the traditional baseline) waits `fixed_silence_ms` of
  silence, then transcribes.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..config import MODELS_DIR, Config
from ..core.telemetry import Telemetry, now
from .asr import Transcriber, dangling, looks_actionable, normalize
from .sources import SR, AudioSource
from .turn import SmartTurn
from .vad import WINDOW, SileroVad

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
    settled: bool = False  # partial that covers all speech so far (decoded at a pause)


class Hearing:
    def __init__(self, source: AudioSource, cfg: Config, tel: Telemetry, emit: Callable[[HearingEvent], None]):
        self.src = source
        self.cfg = cfg
        self.tel = tel
        self.emit = emit
        self.vad = SileroVad(str(MODELS_DIR / "silero_vad_v5.onnx"), threshold=cfg.vad_threshold)
        self.turn = SmartTurn(str(MODELS_DIR / "smart-turn-v3.2-cpu.onnx")) if cfg.endpointing == "smart_turn" else None
        self.asr = Transcriber()
        self.asr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hear-asr")
        self.turn_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hear-turn")
        self.partial_every = cfg.partial_every_ms / 1000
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
        self.asr_pool.shutdown(wait=False, cancel_futures=True)
        self.turn_pool.shutdown(wait=False, cancel_futures=True)

    def _decode(self, audio: np.ndarray) -> Future:
        return self.asr_pool.submit(self.asr.transcribe, audio)

    # main loop
    def _run(self) -> None:
        try:
            self._loop()
        except RuntimeError:  # "cannot schedule new futures after shutdown": stop() closed the pools mid-step
            if not self._stop.is_set():
                raise

    def _loop(self) -> None:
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
        partial_fut: Future | None = None  # background partial decode while speaking
        pause_fut: Future | None = None  # decode of everything said before the current pause
        pause_text: str | None = None
        pause_sent = False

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
                    partial_fut = pause_fut = None
                    ev("start")
                continue

            utt.append(block)
            t = now()
            if state == "speaking":
                if partial_fut is not None and partial_fut.done():
                    text = partial_fut.result() if partial_fut.exception() is None else None
                    partial_fut = None
                    if text and normalize(text) != normalize(last_text):
                        last_text = text
                        ev("partial", text=text, t_last_voice=last_voice_t)
                if unvoiced_run >= PAUSE_WINDOWS:
                    state, pause_checked = "paused", 0
                    ev("pause", t_last_voice=last_voice_t)
                    partial_fut = None  # superseded by the pause decode
                    pause_text, pause_sent = None, False
                    pause_fut = self._decode(audio()) if self.cfg.endpointing != "fixed" else None
                elif partial_fut is None and t - last_partial_t >= self.partial_every:
                    last_partial_t = t
                    partial_fut = self._decode(audio())
                    continue
            if state == "paused":
                if unvoiced_run == 0 and voiced_run > 0:
                    state = "speaking"
                    pause_fut, pause_text = None, None
                    ev("resume")
                    continue
                if pause_fut is not None and pause_text is None and pause_fut.done():
                    pause_text = pause_fut.result() if pause_fut.exception() is None else ""
                if pause_text and not pause_sent:
                    pause_sent = True
                    last_text = pause_text
                    ev("partial", text=pause_text, t_last_voice=last_voice_t, settled=True)
                silence = t - last_voice_t
                commit = None
                if self.cfg.endpointing == "fixed":
                    if silence >= self.cfg.fixed_silence_ms / 1000:
                        text = self._decode(audio()).result()
                        commit = (text, None)
                else:
                    first_check = pause_checked == 0 and silence >= self.cfg.turn_check_ms / 1000
                    second_check = pause_checked == 1 and silence >= 0.45
                    if first_check or second_check:
                        pause_checked += 1
                        a = audio()
                        f_turn = self.turn_pool.submit(self.turn.probability, a)
                        if pause_text is None:
                            # No voice since the pause began, so the words are those decoded then.
                            fut = pause_fut or self._decode(a)
                            pause_text = fut.result() if fut.exception() is None else ""
                        text, p = pause_text, f_turn.result()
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
                        commit = (self._decode(audio()).result(), None)
                if commit is not None:
                    text, p = commit
                    if text and not self._voice_pending():
                        ev("commit", text=text, t_last_voice=last_voice_t, p_turn=p, final=True)
                    elif not text:
                        ev("discard")
                    else:
                        state = "speaking"
                        pause_fut, pause_text = None, None
                        ev("resume")
                        continue
                    state, utt, voiced_run, unvoiced_run = "idle", [], 0, 0
                    partial_fut = pause_fut = None
                    pause_text = None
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
