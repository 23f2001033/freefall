"""ASR backend comparison on this CPU: why Freefall uses Parakeet TDT 110M with incremental decoding.

    python scripts/download_models.py --asr-comparison
    python -m bench.asr_bench

For each backend: compute per audio chunk (streaming) or per utterance (offline),
time from speech end until the full transcript exists, and accuracy on the same
synthesized commands.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

from bench.tts import load, synth
from freefall.config import MODELS_DIR
from freefall.hear.asr import normalize
from freefall.hear.sources import speech_end_index

OUT = Path(__file__).resolve().parent / "results" / "asr.json"
COMMANDS = [
    "click the blue export button",
    "open the settings page and turn on dark mode",
    "click the red button, no wait, the green one",
    "search for wireless headphones",
    "close the popup",
    "scroll down",
]


def same(a, b):
    return normalize(a).replace(" ", "") == normalize(b).replace(" ", "")


def streaming(name: str, rec) -> dict:
    """Feed 20 ms blocks in (simulated) real time. Final = when the full transcript first appears."""
    chunk_ms, lags, correct = [], [], 0
    for text in COMMANDS:
        a = load(synth(text))
        end = speech_end_index(a)
        a = np.concatenate([a[:end], np.zeros(int(1.6 * 16000), np.float32)])
        s = rec.create_stream()
        if "nemotron" in name:
            s.set_option("language", "en")
        final_lag = None
        compute_behind = 0.0
        for i in range(0, len(a), 320):
            s.accept_waveform(16000, a[i : i + 320])
            t0 = time.perf_counter()
            n = 0
            while rec.is_ready(s):
                rec.decode_stream(s)
                n += 1
            dt = time.perf_counter() - t0
            if n:
                chunk_ms.append(dt * 1000 / n)
            compute_behind = max(0.0, compute_behind + dt - 0.02)  # backlog if decoding is slower than real time
            if final_lag is None and same(rec.get_result(s), text):
                final_lag = (i + 320 - end) / 16000 + compute_behind
        txt = rec.get_result(s)
        correct += same(txt, text)
        lags.append(final_lag if final_lag is not None else float("nan"))
    rtf = statistics.median(chunk_ms) / (160 if "nemotron" in name else 320)
    return {
        "type": "streaming",
        "chunk_compute_ms_p50": round(statistics.median(chunk_ms), 1),
        "final_transcript_after_speech_end_ms_p50": round(float(np.nanmedian(lags)) * 1000),
        "correct": f"{correct}/{len(COMMANDS)}",
        "rtf_est": round(rtf, 2),
    }


def offline(name: str, rec) -> dict:
    ms, correct = [], 0
    for text in COMMANDS:
        a = load(synth(text))
        a = a[: speech_end_index(a) + 1600]
        ts = []
        for _ in range(3):
            s = rec.create_stream()
            t0 = time.perf_counter()
            s.accept_waveform(16000, a)
            rec.decode_stream(s)
            ts.append((time.perf_counter() - t0) * 1000)
        ms.append(min(ts))
        correct += same(s.result.text, text)
    return {"type": "offline (incremental re-decode)", "final_decode_ms_p50": round(statistics.median(ms), 1), "correct": f"{correct}/{len(COMMANDS)}"}


def main() -> None:
    m = MODELS_DIR
    res = {}
    nem = m / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11"
    if nem.exists():
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(nem / "encoder.int8.onnx"), decoder=str(nem / "decoder.int8.onnx"), joiner=str(nem / "joiner.int8.onnx"),
            tokens=str(nem / "tokens.txt"), num_threads=4, provider="cpu")
        res["Nemotron 3.5 streaming 0.6B (160 ms chunks)"] = streaming("nemotron", rec)
    kro = m / "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"
    if kro.exists():
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(kro / "encoder.onnx"), decoder=str(kro / "decoder.onnx"), joiner=str(kro / "joiner.onnx"),
            tokens=str(kro / "tokens.txt"), num_threads=2, provider="cpu")
        res["Kroko streaming zipformer"] = streaming("kroko", rec)
    moon = m / "sherpa-onnx-moonshine-base-en-quantized-2026-02-27"
    if moon.exists():
        rec = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=str(moon / "encoder_model.ort"), decoder=str(moon / "decoder_model_merged.ort"), tokens=str(moon / "tokens.txt"), num_threads=4)
        res["Moonshine v2 base"] = offline("moonshine", rec)
    par = m / "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(par / "encoder.int8.onnx"), decoder=str(par / "decoder.int8.onnx"), joiner=str(par / "joiner.int8.onnx"),
        tokens=str(par / "tokens.txt"), num_threads=4, model_type="nemo_transducer")
    res["Parakeet TDT 110M (chosen)"] = offline("parakeet", rec)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        print(f"{k:45s} {v}")


if __name__ == "__main__":
    main()
