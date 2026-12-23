# Freefall: build plan

> Written at the start of the build (23 Dec 2026). Rows marked *Changed after measuring* record where measurement changed the plan. The current design is in [ARCHITECTURE.md](../ARCHITECTURE.md).

A sub-second, voice-driven computer-use agent for Windows, built for the Scogo AI internship challenge ("Put OpenAI's SkyDive to Operation theater").
Deadline: 25 Dec 2026, 18:00 IST.

## 1. The problem, restated

Build an agent that continuously **sees** the screen, **listens** to the user's voice, and **acts** (mouse and keyboard) with under one second of latency.
Benchmark it against the traditional loop: screenshot, model, wait, act, repeat.

The challenge names four hard sub-problems. Each must have a mechanism *and* a measurement:

| # | Sub-problem | What "solved" means |
|---|---|---|
| Q1 | Screen at 30 FPS, model at ~2 FPS: backpressure | No queue ever grows. The model always sees the newest frame. Measured: frames captured vs. frames sent, queue depth over time. |
| Q2 | UI changes while the model is generating click coordinates | No click lands on a stale target. Measured: misclicks on a scenario where the target moves mid-generation. |
| Q3 | The user changes the instruction mid-sentence | The agent acts on what the user finally meant and never on half a sentence. Measured: accuracy on "click X, no wait, Y". |
| Q4 | Stay continuously aware without burning inference credits | Model calls are driven by events, not polling. Measured: calls per minute while idle, calls per task, dollars per task, vs. naive 2 FPS polling. |

Required deliverables: GitHub repo with setup instructions, demo video, `ARCHITECTURE.md`, `BENCHMARKS.md`, a challenges-and-solutions `.docx`, and the resume (supplied by the author).

**Definition of latency.** The time from the user's **last spoken word** (the last speech sample) to the **first input event dispatched** to the OS.
This is the delay a user feels. We also report total task time, time from screen change to reaction (for "when X appears" tasks), and a per-stage breakdown.

## 2. What already exists

Around ten public repos target this exact challenge (as of 23 Dec 2026). What they did and where they fall short:

| Repo | Approach | Reported result | Gap we exploit |
|---|---|---|---|
| sachinG549/skylark (macOS) | Builds a model-generated "screen map" early, matches commands locally | 456 ms median (Claude Haiku 5.5) | One model call per screen change to build the map. Mac only. Fixed-silence end of turn (450 ms). |
| arnav1803/scogo-realtime-agent | Local llama.cpp VLM, WebRTC from browser, 4 loops | 570 ms median, 34/40 correct | Needs an 8 GB GPU. Fixed-pause end of turn. |
| pulkittaneja09/reflex (Windows) | Whisper + Gemini 3.1 Flash-Lite, line-per-command | 1.87 s real-model median (missed < 1 s) | The model stays on the critical path, so model latency dominates. |
| abdul99088, minowau, ShakeelAhmed… | Concurrent loops, mostly **simulated** model and desktop | 0.2–0.8 s (simulated) | The numbers don't come from a real model, screen, or voice. |
| Open-source "Skydive" clones (open-skydive, opendive) | Gemini Live / OpenAI Realtime sessions | No rigorous benchmarks | No baseline comparison. |

**Common gaps:**
1. End of turn uses a **fixed silence timer** (350–700 ms). After the model is hidden, this becomes the biggest remaining latency.
2. The model stays **on the critical path** for grounding, or (Skylark) is called on every screen change to build a map.
3. Results come from simulated models or desktops.
4. Stale clicks are detected and *dropped*, but rarely *re-localized*.

## 3. Component choices

Every choice below was picked as the production-grade option for this machine: Windows 11, i5-1240P, 16 GB, RTX 2050 4 GB, 1920×1080 at 125% DPI.

| Component | Choice | Alternatives considered | Why |
|---|---|---|---|
| Language/runtime | Python 3.12 + `asyncio`, worker threads for blocking I/O | Rust, Node | Best ML/ASR ecosystem. asyncio gives cheap cancellation, which the design relies on. Hot loops (capture, diff) run in numpy/C. |
| Screen capture | **DXGI Desktop Duplication** (`dxcam`), `mss` fallback | `mss`/GDI (~15–30 ms per grab), Windows Graphics Capture | GPU-side copy at up to 240 FPS. Frames arrive only when the desktop changes, so change detection starts at the OS. The cursor is excluded by default. |
| Change detection | Tile-grid diff on a 1/4-scale grayscale frame (numpy/OpenCV) | Perceptual hash, SSIM | Under 1 ms per frame. Gives *where* the screen changed (dirty tiles), not just *whether*. That feeds settle detection, relevance gating and stale-click checks. |
| Microphone | `sounddevice` (PortAudio), 16 kHz mono, 20 ms blocks | PyAudio | Maintained, callback-based, low-latency WASAPI. |
| Voice activity | **Silero VAD** (ONNX) | WebRTC VAD, energy threshold | The industry default for voice agents. Robust to noise. About 1 ms per 32 ms window. |
| Streaming ASR | **NVIDIA Nemotron 3.5 ASR Streaming 0.6B** (int8, 160 ms chunks) via **sherpa-onnx** | faster-whisper (re-decode loops), Vosk, cloud STT | July 2026 state-of-the-art open streaming ASR. Cache-aware streaming gives true partials every 160 ms, and the final text is ready at the endpoint with no re-decode. Local: no network round trip, no key, no cost. |
| ↳ *Changed after measuring* | **NVIDIA Parakeet TDT 110M** (int8, sherpa-onnx), re-decoded incrementally on a worker thread | Nemotron streaming, Kroko zipformer, Moonshine v2 (bench/asr_bench.py) | On this CPU, Nemotron needed 133 ms per 160 ms chunk (RTF 0.83) and delivered the final text 353 ms after speech ended. Parakeet re-decodes a whole utterance in 55 ms, so decoding at the start of a pause overlaps the turn check. |
| End of turn | **Smart Turn v3.2** (Pipecat, ONNX, ~8 MB) on top of VAD silence | Fixed silence timeout (what every competitor uses) | A semantic, audio-native turn classifier at about 10 ms on CPU. Commits about 150–250 ms after a complete sentence, but waits through "click the… uh…". This is the largest latency cut after hiding the model. |
| Vision-language model | **Gemini 3.5 Flash-Lite** (minimal thinking) via official `google-genai` async streaming | Gemini 3.6 Flash, Claude Haiku 5.5, GPT, local VLM | Google's fastest model, natively trained to point (0–1000 coordinates), cheap ($0.30 per million input tokens), supports computer use. The *same* model runs in every benchmark row. |
| Model transport | One persistent, pre-warmed HTTPS/2 client, static prompt prefix for implicit caching, streamed output | New connection per call | Removes the TCP and TLS handshake from the critical path. Streaming lets commands execute before the response ends. |
| Command language | One command per line, compact (`click 412 233 "Save"`, `click #12`, `type "…"`, `key ctrl+s`, `wait`, `done`) | JSON objects, tool calls | Fewer output tokens, and a newline means the command is complete. Executes the moment its line ends. |
| Grounding aid | **Windows UI Automation** (UIA) element index, built in the background with a CacheRequest, plus OCR fallback | Model-only pixels, model-built maps | Zero inference credits. Exact element bounds and names. Allows `click #id`, re-resolved at **execution time** against the live UI (answers Q2). Also a local fast path for unambiguous commands. |
| OS input | Direct Win32 **SendInput** via `ctypes` (absolute virtual-desk coordinates, Unicode typing) | pyautogui (100 ms default pause, legacy calls), pynput | No artificial delays, layout-independent typing, and per-monitor DPI-correct. |
| Stale-click guard | Patch comparison + **template re-localization** (OpenCV `matchTemplate`) + UIA re-resolve | Drop-and-replan only | If a button moved (scroll, layout shift), follow it in about 2 ms instead of paying for another model call. Replan only when the target is truly gone. |
| HUD | Small always-on-top overlay, excluded from capture (`WDA_EXCLUDEFROMCAPTURE`) | Browser dashboard | The user sees transcript, actions and latency live, and the agent never sees its own overlay. |
| Observability | Per-turn spans exported as Chrome Trace JSON (open in Perfetto) + JSONL metrics | Ad-hoc prints | Shows the four loops overlapping on a real timeline. The benchmark reads the same traces. |
| Benchmark environment | Local web "arena" in Edge app mode, reporting ground-truth events over WebSocket; utterances synthesized offline and streamed through the real ASR | Simulated desktop or model | Real screen, real input, real ASR, real model. Reproducible: seeded layouts and identical audio. |
| Remote transport (stretch) | WebRTC via `aiortc`: the browser publishes screen + mic, actions return on a DataChannel | — | Shows the brain/edge split the challenge hints at. Local DXGI stays the default because it adds no encode or jitter buffer (we measure the difference). |
| Tooling | `uv`, `ruff`, `pytest` + `pytest-asyncio`, `matplotlib` for charts | — | Standard. |

## 4. Architecture in one picture

```
             ┌───────────────── shared state (versioned, lock-free reads) ─────────────────┐
 observe ──► │ LatestFrame slot (seq, t, pixels, dirty tiles)   ScreenIndex (UIA elements)  │
 (thread)    │ Intent (text, version, status: partial/committed)  Task (goal, history)      │
 listen  ──► │                                                                              │
 (thread +   └──────────────────────────────────────────────────────────────────────────────┘
  asyncio)        │ events: intent.partial / intent.commit / screen.settled / exec.stale
                  ▼
 infer (asyncio): speculative call on stable partials → commit gate → stream → line parser
                  │ Command(task, intent_v, frame_seq, …)
                  ▼
 execute (asyncio): valid? → intent current? → target unchanged / re-localize / re-resolve? → SendInput
                  └── stale → drop + ask infer to replan;  barge-in → flush queue
```

## 5. Latency budget (target, from last spoken word)

| Stage | Traditional loop | Freefall target |
|---|---|---|
| End-of-turn detection | 700 ms fixed silence | 150–250 ms (VAD + Smart Turn) |
| Final transcript | +100–300 ms (batch STT) | ~0 ms (streaming ASR is already up to date) |
| Screenshot + encode | 30–60 ms (GDI + PNG) | ~0 ms (newest frame, pre-encoded on settle) |
| Model to first complete command | 800–1500 ms (full response) | Hidden by speculation during speech, or ~400–700 ms streamed |
| Execute | 100 ms+ (pyautogui pause) | < 5 ms (SendInput + guard) |
| **Total** | **~1.7–2.6 s** | **~0.25–0.8 s** |

## 6. Benchmark plan

- **Arena scenarios** (seeded, randomized layouts):
  1. Static click among about 16 labeled buttons.
  2. Multi-step: type into a search box and submit.
  3. **Moving target**: the target jumps while the model is generating (Q2).
  4. **Mid-sentence correction**: "click the red one, no wait, the blue one" (Q3).
  5. **React to change**: "when the banner appears, close it" (reaction latency).
  6. **Idle**: 60 s of animated screen with no instruction (Q4: calls per minute).
- **Rows** (same model, prompt, image size, ASR and machine): the traditional sequential loop, Freefall, and an **ablation ladder** that switches one optimization on at a time. The ladder shows how many milliseconds each mechanism removes.
- **Metrics**: p50, p90 and p99 latency; success rate; misclicks; model calls; tokens; dollars per task; per-stage breakdown; speculation hit rate.
- **Outputs**: `bench/results/*.jsonl`, charts in `docs/img/`, tables pasted into `BENCHMARKS.md`, and a sample Perfetto trace.

## 7. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Plan, repo skeleton, hardware probes | This file. Capture, mic and UIA verified on this laptop. |
| M1 | Perception: DXGI capture, latest slot, tile diff, settle detector | 30 FPS capture, < 2 ms diff, unit tests. |
| M2 | Hearing: mic → VAD → streaming ASR → Smart Turn → versioned intent | Live partials on screen, commit about 200 ms after speech ends. |
| M3 | Acting: SendInput, command parser, UIA index, guard with re-localization | Unit tests for parser and guard. Clicks land at correct DPI. |
| M4 | Thinking: Gemini streaming client, prompt, speculative and committed calls, cancellation | Real end-to-end run on the desktop. |
| M5 | Traditional baseline + arena + bench harness + utterance audio | Both agents run all scenarios. |
| M6 | Benchmarks, ablations, charts | `BENCHMARKS.md` filled with real numbers. |
| M7 | HUD, demo script, README, `ARCHITECTURE.md`, `.docx` | Ready to record. |
| M8 | (Stretch) WebRTC remote mode, hedged requests | Measured, documented. |
| M9 | Author records demo video, reviews, makes repo public, submits | Before 25 Dec 12:00 IST (6 h buffer). |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Gemini latency is high or variable on the account tier | Speculation hides it. Hedged requests cut the tail. Report honestly with percentiles. Fast path for unambiguous commands. |
| DXGI fails on the hybrid Intel/NVIDIA laptop | Probe both adapters. Fall back to `mss`. |
| Nemotron ASR too slow on CPU | **Happened.** Switched to Parakeet TDT 110M with incremental re-decoding (see the component table). |
| UIA is slow or empty for some apps (Chromium/Electron) | Strict time budget, foreground window only, vision fallback. Chromium exposes UIA once a client queries it. |
| DPI mismatch between capture and input | Per-monitor DPI awareness v2 set at process start. Coordinates kept in physical pixels end to end. |
| Benchmarks hijack the mouse | Arena runs in a dedicated window. The author is told before runs. A failsafe hotkey stops the agent. |
