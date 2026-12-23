"""Silero VAD v5 on onnxruntime (one 32 ms window per call, about 0.1 ms)."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

WINDOW = 512  # samples at 16 kHz = 32 ms
CONTEXT = 64


class SileroVad:
    def __init__(self, path: str, threshold: float = 0.5):
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self.threshold = threshold
        self.neg_threshold = max(0.0, threshold - 0.15)
        self._sr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)

    def process(self, samples: np.ndarray) -> list[float]:
        """Feed float32 mono 16 kHz samples. Returns one speech probability per complete 32 ms window."""
        self._buf = np.concatenate([self._buf, samples.astype(np.float32, copy=False)])
        probs: list[float] = []
        while len(self._buf) >= WINDOW:
            chunk, self._buf = self._buf[:WINDOW], self._buf[WINDOW:]
            x = np.concatenate([self._context, chunk])[None, :]
            out, self._state = self.sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
            self._context = chunk[-CONTEXT:]
            probs.append(float(out[0, 0]))
        return probs
