"""Download the local speech models into ./models (idempotent).

Required:
- Silero VAD v5 (ONNX)                          ~2 MB
- Smart Turn v3.2 CPU (ONNX, int8)              ~8 MB
- Parakeet TDT 110M transducer (int8)           ~100 MB, via sherpa-onnx

Optional (--asr-comparison: only for bench/asr_bench.py):
- Nemotron 3.5 ASR Streaming 0.6B (int8)        ~450 MB, 160 ms chunks
- Kroko streaming zipformer (en)                ~55 MB
- Moonshine v2 base (en, quantized)             ~105 MB
"""

from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
REQUIRED_ARCHIVES = ["sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"]
COMPARISON_ARCHIVES = [
    "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11",
    "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
    "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
]
FILES = {
    "silero_vad_v5.onnx": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx",
    "smart-turn-v3.2-cpu.onnx": "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
}


def _fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def _archive(name: str) -> None:
    d = MODELS / name
    if d.exists():
        return
    archive = MODELS / f"{name}.tar.bz2"
    if not archive.exists():
        _fetch(f"{REL}/{name}.tar.bz2", archive)
    print("extracting", archive.name)
    with tarfile.open(archive) as t:
        t.extractall(MODELS, filter="data")
    archive.unlink()


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    for name, url in FILES.items():
        dest = MODELS / name
        if not dest.exists():
            _fetch(url, dest)
    for name in REQUIRED_ARCHIVES + (COMPARISON_ARCHIVES if "--asr-comparison" in sys.argv else []):
        _archive(name)
    print("models ready in", MODELS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
