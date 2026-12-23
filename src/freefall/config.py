"""Runtime configuration.

Every latency optimization is a flag, so the benchmark can switch them on one at
a time (the ablation ladder) while the model, prompt and image size stay fixed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


@dataclass(frozen=True)
class Config:
    # model (identical for every agent we compare)
    model: str = "gemini-3.5-flash-lite"
    thinking_level: str = "minimal"
    media_resolution: str = "medium"  # low | medium | high
    image_max_side: int = 1280
    jpeg_quality: int = 80
    max_output_tokens: int = 256

    # perception
    capture_fps: int = 30
    settle_ms: int = 150
    pixel_thresh: int = 18
    tile: int = 16  # tile edge on the 1/4-scale frame (64 px at full res)
    tile_frac: float = 0.01
    significant_tiles: int = 3

    # hearing
    endpointing: str = "smart_turn"  # smart_turn | fixed
    fixed_silence_ms: int = 500  # what typical voice pipelines use (OpenAI Realtime server-VAD default)
    turn_check_ms: int = 100  # silence before asking Smart Turn
    turn_threshold: float = 0.5
    max_silence_ms: int = 1200  # commit anyway after this much silence
    vad_threshold: float = 0.5
    mic_device: str | None = None
    partial_every_ms: int = 250  # re-decode cadence while speaking (on a worker thread)

    # pipeline optimizations (each can be ablated)
    streaming: bool = True  # stream model output, execute each command as soon as its line is complete
    concurrent_perception: bool = True  # newest frame always ready (vs. capture on demand)
    preencode: bool = True  # JPEG-encode the newest frame as soon as the screen settles
    speculate: bool = True  # start inference on stable partial transcripts, commit on end of turn
    spec_stable_ms: int = 120
    guard: bool = True  # verify the click target is unchanged at execution time
    relocalize: bool = True  # follow a moved target with template matching instead of replanning
    uia_index: bool = True  # accessibility-tree element index (zero inference cost)
    fast_path: bool = True  # resolve unambiguous "click <label>" commands locally
    hedge_ms: int = 0  # >0: send a duplicate request if no first token after this many ms
    keepalive_s: float = 45.0  # ping (no quota cost) to keep the HTTP/2 connection warm while idle
    rpm_limit: int = 14  # client-side requests/minute budget; the Gemini free tier allows 15. 0 = unlimited (paid keys)
    spec_reserve: int = 3  # speculate only while more request slots than this are free

    # execution
    dry_run: bool = False
    stitch_window_ms: int = 3000  # a new utterance this soon after a commit, before any action, continues it
    # First action never earlier than this after the last word (safety vs. early endpointing). Measured:
    # mid-sentence comma pauses are 360-440 ms, and barge-in needs ~60 ms to see speech resume.
    act_grace_ms: int = 550
    post_action_quiet_ms: int = 250  # no visual change within this window -> action had no visible effect
    effect_timeout_ms: int = 2500
    max_steps: int = 12

    hud: bool = True
    hud_recordable: bool = False  # True: screen recorders see the HUD; the agent's frames mask it instead
    hud_pos: str = "bottom-left"  # top-left | top-right | bottom-left | bottom-right
    trace_dir: Path = field(default=ROOT / "runs")

    def with_(self, **kw) -> Config:
        return replace(self, **kw)

    @classmethod
    def from_env(cls, **overrides) -> Config:
        _load_dotenv()
        kw = {}
        names = {f.name for f in fields(cls)}
        for name in names:
            env = os.environ.get(f"FREEFALL_{name.upper()}")
            if env is not None:
                kw[name] = env
        kw.update(overrides)
        cfg = cls()
        typed = {}
        for f in fields(cls):
            if f.name in kw:
                typed[f.name] = _coerce(kw[f.name], type(getattr(cfg, f.name)))
        return replace(cfg, **typed)


def _coerce(v, typ):
    if not isinstance(v, str) or typ is str:
        return v
    if typ is bool:
        return v.strip().lower() in ("1", "true", "yes", "on")
    if typ in (int, float):
        return typ(v)
    if typ is type(None):
        return v or None
    return v


_dotenv_loaded = False


def _load_dotenv() -> None:
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    _dotenv_loaded = True
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=True)
    except ImportError:
        pass


def gemini_api_key() -> str:
    _load_dotenv()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    return key.strip()


# Baseline ("traditional sequential loop") = every pipeline optimization off.
TRADITIONAL = dict(
    endpointing="fixed",
    streaming=False,
    concurrent_perception=False,
    preencode=False,
    speculate=False,
    guard=False,
    relocalize=False,
    uia_index=False,
    fast_path=False,
    hedge_ms=0,
    act_grace_ms=0,
)
