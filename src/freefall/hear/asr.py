"""Speech recognition backend.

Parakeet TDT 110M (NVIDIA, int8, via sherpa-onnx), run incrementally: the current
utterance is re-decoded every ~250 ms for partials and once more at end of turn.
On this laptop's CPU that beats true streaming ASR on time-to-final-transcript.
See BENCHMARKS.md: Nemotron 3.5 streaming needs ~135 ms of compute per 160 ms
chunk (real-time factor 0.85) and emits the last word ~250 ms after speech ends,
while Parakeet decodes a whole 1.4 s command in ~55 ms.
"""

from __future__ import annotations

import re

import numpy as np

from ..config import MODELS_DIR

PARAKEET = MODELS_DIR / "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"


class Transcriber:
    def __init__(self, threads: int = 4):
        import sherpa_onnx

        d = PARAKEET
        if not (d / "encoder.int8.onnx").exists():
            raise FileNotFoundError(f"ASR model missing in {d}; run: python scripts/download_models.py")
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=threads,
            model_type="nemo_transducer",
        )
        self.transcribe(np.zeros(16000, dtype=np.float32))  # warm up the ORT session

    def transcribe(self, audio: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(16000, audio.astype(np.float32, copy=False))
        self.rec.decode_stream(s)
        return s.result.text.strip()


_PUNCT = re.compile(r"[^\w\s']")


def normalize(text: str) -> str:
    """Comparison key for transcripts: lowercase, no punctuation, single spaces."""
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


_ACTION_WORDS = re.compile(
    r"\b(click|press|tap|hit|open|close|select|choose|type|write|enter|search|scroll|go|show|turn|switch|"
    r"check|uncheck|toggle|play|pause|stop|save|delete|remove|add|create|start|launch|find|submit|cancel|"
    r"minimi[sz]e|maximi[sz]e|refresh|reload|copy|paste|undo|when|dismiss|accept|reject|send|reply|mark)\b"
)


def looks_actionable(norm_text: str) -> bool:
    """Has a command verb and at least one more word."""
    return len(norm_text.split()) >= 2 and bool(_ACTION_WORDS.search(norm_text))
