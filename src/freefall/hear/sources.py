"""Audio sources: the real microphone, and a virtual one for reproducible benchmarks.

Both deliver float32 mono 16 kHz blocks of 20 ms through `read()`. The virtual mic
streams silence in real time and, when asked, plays an utterance at exactly real
time. It records the instant its last *speech* sample went out, which is the
benchmark's "last word" timestamp.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Protocol

import numpy as np

SR = 16000
BLOCK = 320  # 20 ms


class AudioSource(Protocol):
    def start(self) -> None: ...
    def read(self, timeout: float = 0.1) -> tuple[float, np.ndarray] | None: ...
    def stop(self) -> None: ...


class MicSource:
    def __init__(self, device: str | int | None = None):
        self.device = device
        self._q: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(maxsize=500)
        self._stream = None
        self.overflows = 0

    def start(self) -> None:
        import sounddevice as sd

        dev = self.device
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)

        def cb(indata, frames, time_info, status):
            if status:
                self.overflows += 1
            try:
                self._q.put_nowait((time.perf_counter(), indata[:, 0].copy()))
            except queue.Full:
                pass

        self._stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK, device=dev, callback=cb, latency="low"
        )
        self._stream.start()

    def read(self, timeout: float = 0.1) -> tuple[float, np.ndarray] | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


class VirtualMic:
    """Real-time paced audio: silence, plus utterances injected with play()."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(maxsize=1000)
        self._pending: np.ndarray | None = None
        self._pos = 0
        self._speech_end_sample = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="virtual-mic", daemon=True)
        self.last_speech_end_t: float | None = None
        self.playing = threading.Event()
        self._done_cb = None

    def start(self) -> None:
        self._thread.start()

    def play(self, audio: np.ndarray, speech_end_sample: int | None = None, on_speech_end=None) -> None:
        """Queue an utterance. `speech_end_sample` is the index just past the last voiced sample."""
        with self._lock:
            self._pending = audio.astype(np.float32)
            self._pos = 0
            self._speech_end_sample = len(audio) if speech_end_sample is None else speech_end_sample
            self.last_speech_end_t = None
            self._done_cb = on_speech_end
            self.playing.set()

    def _run(self) -> None:
        t0 = time.perf_counter()
        n = 0
        silence = np.zeros(BLOCK, dtype=np.float32)
        while not self._stop.is_set():
            target = t0 + n * BLOCK / SR
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            block = silence
            cb = None
            with self._lock:
                if self._pending is not None:
                    seg = self._pending[self._pos : self._pos + BLOCK]
                    end_before = self._pos < self._speech_end_sample
                    self._pos += BLOCK
                    if len(seg) < BLOCK:
                        seg = np.concatenate([seg, silence[: BLOCK - len(seg)]])
                    block = seg
                    if end_before and self._pos >= self._speech_end_sample:
                        # Exact instant of the last voiced sample inside this block.
                        frac = (self._speech_end_sample - (self._pos - BLOCK)) / BLOCK
                        self.last_speech_end_t = time.perf_counter() - (1 - frac) * BLOCK / SR
                        cb = self._done_cb
                    if self._pos >= len(self._pending):
                        self._pending = None
                        self.playing.clear()
            try:
                self._q.put_nowait((time.perf_counter(), block))
            except queue.Full:
                pass
            if cb is not None:
                try:
                    cb(self.last_speech_end_t)
                except Exception:
                    pass
            n += 1

    def read(self, timeout: float = 0.1) -> tuple[float, np.ndarray] | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()


def speech_end_index(audio: np.ndarray, thresh: float = 0.01, win: int = 160) -> int:
    """Index just past the last window whose RMS exceeds `thresh` (trailing-silence trim)."""
    n = len(audio) // win
    if n == 0:
        return len(audio)
    rms = np.sqrt((audio[: n * win].reshape(n, win) ** 2).mean(axis=1))
    voiced = np.nonzero(rms > thresh)[0]
    return int((voiced[-1] + 1) * win) if len(voiced) else 0
