"""Offline utterance synthesis with the Windows speech engine (System.Speech, no network).

Benchmarks feed these WAVs through the *real* hearing pipeline (VAD -> streaming
ASR -> end-of-turn) via the virtual mic. Every agent therefore hears byte-identical
audio, and the "last word" timestamp is exact.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # never flash a console window

AUDIO_DIR = Path(__file__).resolve().parent / "audio"

_PS = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice = '{voice}'
if ($voice) {{ try {{ $s.SelectVoice($voice) }} catch {{ }} }}
$s.Rate = {rate}
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile('{path}', $fmt)
$t = [Console]::In.ReadToEnd()
if ($t.StartsWith('<speak')) {{ $s.SpeakSsml($t) }} else {{ $s.Speak($t) }}
$s.Dispose()
"""


def voices() -> list[str]:
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "(New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices() | % { $_.VoiceInfo.Name }"
    )
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, creationflags=NO_WINDOW)
    return [v.strip() for v in out.stdout.splitlines() if v.strip()]


def ssml(text: str) -> str:
    """Wrap text that contains [pause 600] markers into SSML with real <break/>s (continuous prosody)."""
    import re

    body = re.sub(r"\[pause (\d+)\]", r'<break time="\1ms"/>', text)
    return f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">{body}</speak>'


def synth(text: str, voice: str = "", rate: int = 1) -> Path:
    """WAV path for `text` (cached). 16 kHz mono int16. "[pause N]" inserts an N ms hesitation."""
    if "[pause" in text:
        text = ssml(text)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{voice}|{rate}|{text}".encode()).hexdigest()[:12]
    path = AUDIO_DIR / f"{key}.wav"
    if path.exists():
        return path
    script = _PS.format(voice=voice.replace("'", "''"), rate=rate, path=str(path).replace("'", "''"))
    subprocess.run(["powershell", "-NoProfile", "-Command", script], input=text, text=True, check=True, capture_output=True, creationflags=NO_WINDOW)
    return path


def load(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000, sr
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--voices":
        print("\n".join(voices()))
    else:
        p = synth(" ".join(sys.argv[1:]) or "click the blue export button")
        print(p, len(load(p)) / 16000, "s")
