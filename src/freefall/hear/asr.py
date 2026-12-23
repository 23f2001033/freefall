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
