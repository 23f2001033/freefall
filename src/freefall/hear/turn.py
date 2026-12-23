"""Smart Turn v3.2: is the user done talking?

An 8 MB audio-native classifier (Pipecat) that looks at the prosody and wording of
the last 8 s of audio. It tells a finished command ("click save.") apart from a
pause inside one ("click the… uh…"). That lets us commit about 100 ms after a
finished sentence instead of waiting a fixed 500-800 ms of silence, without
cutting people off mid-thought.

The Whisper log-mel front end is reimplemented in numpy (verified against
transformers' WhisperFeatureExtractor in tests), so the runtime needs no
transformers or torch.
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 80
SECONDS = 8
N_SAMPLES = SECONDS * SR


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mel = f / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mel)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    freqs = f_sp * m
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)


def mel_filters() -> np.ndarray:
    """Slaney-scale, Slaney-normalized mel filterbank (librosa default), shape (n_mels, n_freqs)."""
    n_freqs = N_FFT // 2 + 1
    fft_freqs = np.linspace(0, SR // 2, n_freqs)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), N_MELS + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (hz_pts[2 : N_MELS + 2] - hz_pts[:N_MELS])
    return weights * enorm[:, None]


_MEL = mel_filters()
_WINDOW = np.hanning(N_FFT + 1)[:-1]  # periodic Hann


def whisper_features(audio: np.ndarray) -> np.ndarray:
    """Whisper log-mel features for the last 8 s (left-padded with zeros), shape (80, 800).

    A short command leaves most of the 8 s window as zero padding. After
    normalization every frame inside the padding is the same constant, so its
    spectrum is computed once and broadcast. That is a ~4x speed-up for a
    2 s utterance, with identical output.
    """
    x = audio.astype(np.float64)
    if len(x) > N_SAMPLES:
        x = x[-N_SAMPLES:]
    pad = N_SAMPLES - len(x)
    if pad:
        x = np.pad(x, (pad, 0))
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (len(x) - N_FFT) // HOP
    # frames lying entirely inside the constant region [0, N_FFT//2 + pad)
    const_end = N_FFT // 2 + pad if pad > N_FFT // 2 + 1 else 0
    k = max(0, min(n_frames, (const_end - N_FFT) // HOP + 1)) if const_end >= N_FFT else 0
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(k, n_frames)[:, None]
    power = np.empty((n_frames, N_FFT // 2 + 1))
    power[k:] = np.abs(np.fft.rfft(x[idx] * _WINDOW, n=N_FFT, axis=1)) ** 2
    if k:
        power[:k] = np.abs(np.fft.rfft(x[:N_FFT] * _WINDOW, n=N_FFT)) ** 2
    mel = _MEL @ power.T  # (80, frames)
    log_spec = np.log10(np.maximum(mel, 1e-10))[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


class SmartTurn:
    def __init__(self, path: str):
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 4
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def probability(self, audio: np.ndarray) -> float:
        """P(turn complete) for float32 16 kHz audio of the current utterance."""
        feats = whisper_features(audio)[None, :, :]
        out = float(self.sess.run(None, {self.input_name: feats})[0].reshape(-1)[0])
        if out < 0.0 or out > 1.0:  # some exports emit raw logits
            out = 1.0 / (1.0 + np.exp(-out))
        return out
