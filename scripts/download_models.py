"""Download the local speech models into ./models (idempotent).

- Silero VAD v5 (ONNX)                       ~2 MB
- Smart Turn v3.2 CPU (ONNX, int8)           ~8 MB
- Nemotron 3.5 ASR Streaming 0.6B (int8)     ~450 MB, 160 ms chunks, via sherpa-onnx
"""

from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

ASR_NAME = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11"
FILES = {
    "silero_vad_v5.onnx": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx",
    "smart-turn-v3.2-cpu.onnx": "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
}
ASR_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{ASR_NAME}.tar.bz2"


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


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    for name, url in FILES.items():
        dest = MODELS / name
        if not dest.exists():
            _fetch(url, dest)
    asr_dir = MODELS / ASR_NAME
    if not asr_dir.exists():
        archive = MODELS / f"{ASR_NAME}.tar.bz2"
        if not archive.exists():
            _fetch(ASR_URL, archive)
        print("extracting", archive.name)
        with tarfile.open(archive) as t:
            t.extractall(MODELS, filter="data")
        archive.unlink()
    print("models ready in", MODELS)
    for p in sorted(MODELS.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(MODELS)}  {p.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
