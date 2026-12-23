# Freefall architecture

Freefall is a voice-driven computer-use agent for Windows. It watches the screen, listens to the microphone, and drives the real mouse and keyboard. The model is Gemini 3.5 Flash-Lite, the same model the traditional loop uses in every benchmark. The difference is the pipeline around the model.

The traditional loop runs one stage at a time: wait for silence, take a screenshot, call the model, wait for the whole reply, act, sleep, repeat. Freefall runs four loops concurrently, and they share versioned state. Most of the model's latency is hidden behind the user's own speech. Every action is checked against the live screen at the moment it runs.

Measured results are in [BENCHMARKS.md](BENCHMARKS.md). This document explains the mechanisms.

## The four loops

```
          ┌─ observe (OS thread) ──────────────────┐        ┌─ listen (OS thread) ─────────────────────┐
          │ DXGI capture ≤30 FPS (only on change)  │        │ mic 16 kHz → Silero VAD (32 ms windows)  │
          │ 1/4-scale gray → 16×16 tile diff       │        │ Parakeet re-decode every 250 ms (worker) │
          │ settle detection → JPEG pre-encode     │        │ pause: decode now; 100 ms: Smart Turn    │
          └──────────┬─────────────────────────────┘        └──────────────┬───────────────────────────┘
                     │ publish(frame)                                        │ voice / partial / pause / commit
                     ▼                                                       ▼
   LatestSlot[Frame]  (one value, versioned, never a queue)     IntentTracker  (text, status, version)
   UiaIndex snapshot  (accessibility tree, refreshed on change)
                     │                                                       │
                     └────────────────────────┬──────────────────────────────┘
                                              │ poke (level-triggered: "something changed, look at the state")
                                              ▼
          ┌─ infer (asyncio task) ──────────────────────────────────────────────────────────────────────┐
          │ barge-in hold · speculate on stable partials · commit · replan · watch                        │
          │ streaming Gemini call → line parser → each complete line is a Command                         │
          └──────────────────────────────────────────┬──────────────────────────────────────────────────┘
                                                     │ Command(task, call, frame it was planned on, …)
                                                     ▼
          ┌─ execute (asyncio task) ────────────────────────────────────────────────────────────────────┐
          │ still current? → grace window → target unchanged / follow it / re-resolve → SendInput         │
          │ stale → drop + kill the rest of that stream + replan        wait/watch → hand back to infer   │
          └─────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Loop | Runs on | Rate | Work | Output |
|---|---|---|---|---|
| observe | OS thread | up to 30 FPS. DXGI only returns a frame when the desktop changed | capture, downscale, tile diff, settle detection, JPEG pre-encode on settle | newest `Frame` in a `LatestSlot`; `screen.change` and `screen.settled` events |
| listen | OS thread, plus one ASR worker and one turn-model worker | one 32 ms VAD window at a time | VAD, incremental ASR, end of turn | `HearingEvent`s, folded into a versioned intent |
| infer | asyncio task | event-driven, never polls | decides what to do from the current state, runs model calls | `Command`s for the executor |
| execute | asyncio task | one command at a time | validity, grace, guard, input dispatch, effect detection | `exec.dispatch`, plus replan and watch requests |

Heavy work stays off the event loop: capture and hearing run on their own threads, and encoding and UIA run in worker threads. Blocking libraries (dxcam, onnxruntime, COM) never stall the loop. The asyncio side does the parts that need cheap, immediate cancellation: model streams, the command queue and timers. Cancellation is the main control mechanism of the design. Cancelling a model call closes its HTTP/2 stream, so a superseded call stops costing tokens.

Code: [agent.py](src/freefall/agent.py) wires the loops together. [core/slot.py](src/freefall/core/slot.py), [perception/observer.py](src/freefall/perception/observer.py), [hear/hearing.py](src/freefall/hear/hearing.py), [think/thinker.py](src/freefall/think/thinker.py) and [act/executor.py](src/freefall/act/executor.py) hold the rest.

## Life of one instruction

The user says "click the green approve button". In order:

1. **First phoneme.** The VAD flags voice within one or two 32 ms windows, and hearing emits a `voice` event before any word is recognised. If a task is running, the executor is *held*: the user may be correcting it. If it turns out to be noise, the hold is released.
2. **While speaking.** The ASR re-decodes the utterance every 250 ms on a worker thread, so voice detection never waits for a decode. The partial transcript grows: "click the", "click the green", "click the green approve button". Each partial bumps the intent version.
3. **Speculation.** When a partial has been unchanged for 120 ms, contains a command verb and does not look unfinished, the thinker starts a model call on it. It uses the newest frame, whose JPEG was usually already encoded when the screen last settled. The commands that stream back are **buffered, not executed**.
4. **Last word.** Two silent VAD windows (64 ms) mark a pause, and everything said so far is decoded at once (~55 ms). At 100 ms of silence, the Smart Turn classifier judges the audio (~45 ms). A text-side gate rejects obviously unfinished text ("click the…", "when the banner appears,"). If the turn is complete, the intent is **committed**, typically 150–250 ms after the last word.
5. **Adoption.** If the committed words equal the speculated words (after normalisation), the in-flight call is adopted and its buffered commands are released. Otherwise it is cancelled and a fresh call starts on the final text.
6. **Execute.** The first action fires no earlier than 550 ms after the last word (the grace window). The guard compares the 112×56 px patch around the target in the planned frame with the newest frame (~0.1 ms). If the patch is unchanged, SendInput fires (~0.15 ms).

For an unambiguous command ("click approve") whose label matches exactly one accessibility element, step 3 is skipped entirely: the click resolves locally with no model call.

The phases overlap. In the traditional loop, steps 2–6 happen one after another, and only after a fixed silence timeout. Every run writes a Chrome-trace timeline of these spans to `runs/` (open it in [Perfetto](https://ui.perfetto.dev)). The overlap is visible there directly.

## The four hard questions

### Q1. The screen streams at 30 FPS but the model handles ~2 FPS: backpressure

**There is no queue, so nothing can back up.**

- **The OS does the first filtering.** DXGI Desktop Duplication returns a new frame only when something on the desktop changed (`grab()` returns `None` otherwise). A static screen costs nothing. A grab costs 3.7 ms p50, against 41 ms for a GDI screenshot.
- **Only real changes are published.** Each delivered frame is downscaled to 1/4-scale grayscale (1.8 ms) and diffed against the last published frame in 16×16 tiles (0.4 ms). It is published only if some tile changed. The tile grid also records *where* the screen changed. The executor, the watch logic and the settle detector all use that ([perception/change.py](src/freefall/perception/change.py)).
- **The mailbox is one slot.** `LatestSlot` ([core/slot.py](src/freefall/core/slot.py)) holds a single value with a version number:
  - `publish()` overwrites the value and counts any frame that was never read as dropped.
  - Consumers either `peek()` at the newest value or `await wait_newer(version)`.
  - A 30 FPS producer and a 2 calls/s consumer can never build a backlog.
- **The model always sees the newest frame.** It never sees a queued one. A model call reads the slot when the request is built. The JPEG is pre-encoded when the screen settles (no change for 150 ms), so encoding (6 ms) is usually off the critical path ([perception/frame.py](src/freefall/perception/frame.py)).
- **Change events are separated by size.** "Significant" changes (at least 3 tiles) can wake the thinker, and only when a watch is armed. A blinking caret or a ticking clock never does.

### Q2. The UI changes while the model is generating click coordinates

**Every command is checked against the live screen at the moment it executes, and it follows its target if the target moved.**

Each pointer command carries the exact frame the model looked at, plus its task and call ids. Before dispatch, the executor ([act/executor.py](src/freefall/act/executor.py)) works through these checks in order:

1. **Still current?** Commands from a superseded task, or from a call that was killed, are dropped.
2. **Has the screen caught up?** An earlier action in the same plan may have changed the screen after that frame was captured. If so, the executor waits for the effect to settle. Otherwise, if the area around the target is animating, it waits up to 400 ms for it to settle.
3. **Guard** ([act/guard.py](src/freefall/act/guard.py)):
   - It takes the 112×56 px patch around the target in the planned frame and compares it with the same patch in the newest frame.
   - **Unchanged** (mean absolute difference ≤ 6): click as planned, ~0.1 ms.
   - **Changed:** search a ±320 px window for the old patch, coarse-to-fine. The match is correlated at half resolution, then the best two peaks are re-scored at full resolution.
     - If the best score is ≥ 0.86 and the best other location is at least 0.04 lower, the target **moved**: click where it is now. That takes ~4–5 ms and **no model call** (scrolls, banners pushing content down, reflows).
     - If two spots score about the same, as two "Export" buttons in different colours do, **colour decides**. Grayscale correlation ignores fill colour, so both candidates are compared with the planned patch in full colour. Only a clear difference counts.
     - Otherwise the target is **stale**: drop the command, cancel the rest of that model stream (its remaining coordinates refer to a screen that no longer exists), and replan on a fresh frame.
   - A patch too flat to track is treated as stale, never guessed.
4. **Accessibility elements.** `click #12` refers to an element in the UI Automation snapshot that was in the prompt. It is **re-resolved against the live accessibility tree** at execution time, so the click goes to where the element is *now*, or the command goes stale if it's gone ([perception/uia.py](src/freefall/perception/uia.py)).

The benchmark's *moving* scenario pushes the whole layout down by 110 px, 120 ms after the model request goes out, which is while the coordinates are being generated. Its layouts include a same-label decoy in another colour, so the accessibility fast path cannot answer and the model has to look.

### Q3. The user changes the instruction mid-sentence

There are several layers, so a half-finished sentence is never executed:

1. **End of turn listens to meaning, not just silence** ([hear/hearing.py](src/freefall/hear/hearing.py)):
   - Silence starts the check, but the commit decision combines:
     - Smart Turn v3.2, an audio model that hears whether the intonation sounds finished;
     - a text gate: an utterance ending in a function word ("click the…"), a comma ("when the banner appears,"), or a bare condition with no command yet is unfinished.
   - A second check at 450 ms lets a complete command through if the audio model is unsure.
   - After 1.2 s of silence it commits anyway.
   - The words are decoded once, when the pause begins, and both checks reuse that text. Re-decoding trailing silence can make the recognizer "complete" a half-sentence with an invented word, for example "open the…" becoming "Open the room."
2. **Speculation is keyed to the exact words.** A speculative call is adopted only if the final transcript matches its partial word for word. Otherwise it is cancelled. Its buffered commands never run, so speculation can cost tokens but can never cause a wrong action.
3. **Barge-in.** When the user starts speaking over a running task, the executor is held immediately, on the VAD `voice` event and before any words are recognised.
4. **Supersede.** A new commit cancels the previous task, its in-flight model calls and its queued commands. Every command carries its task, so a late line from an old stream is dropped at the executor.
5. **Correction context.** "Click export, no wait, click archive" is one utterance. The prompt tells the model to follow the final intent. If the correction arrives as a separate utterance, the model gets the previous instruction as context.
6. **Stitching.** A long hesitation ("click the… [700 ms] …archive button") can still produce two commits. If the first task has not acted yet, the second utterance continues it instead of replacing it.
7. **Grace window.** The first action of a task never fires sooner than 550 ms after the last word. If end of turn was declared too early, the user is still talking inside that window, and the barge-in hold catches it. The number is measured: mid-sentence comma pauses in the benchmark voice are 360–440 ms, and the barge-in hold needs about 60 ms to see speech resume. It was 200 ms until the first real-model pilot, where "click filter, no wait, click reports" clicked Filter through the accessibility fast path inside such a pause. The window costs nothing whenever the model is needed (its reply takes longer); it only delays fast-path clicks.

### Q4. Stay continuously aware without burning inference credits

**Awareness is local; only decisions use the model.**

- **Awareness runs on the device.** Capture, diffing, VAD, speech recognition, turn detection and the accessibility index all run locally. While idle on a screen with a ticking clock and a rotating banner, the whole agent uses about a quarter of one CPU core and makes zero model calls. That figure needed a fix: OpenCV's thread pool busy-waits after every call by default, which alone cost 30–40 % of a core. See [`__init__.py`](src/freefall/__init__.py).
- **Model calls are triggered by events and never polled.** There are four triggers:
  - an end of turn (commit);
  - a stable partial (speculation, at most one in flight);
  - a replan, when the model said `wait`, a target went stale, or a reply had no terminal command;
  - a watched region changing.
- **"When X appears, do Y" is watched locally.** The model answers `watch [y0, x0, y1, x1]` and ends its turn. The observer's tile diff and a region comparison decide locally when that region changed. Only then is the model called again. A traditional loop has to keep re-asking the model whether X has appeared yet. Three details make it reliable:
  - **The baseline is the frame the model saw**, not the screen when the reply arrives. A slow reply (4–5 s on a busy free tier) can arrive after X has already appeared. Comparing with the latest frame would then wait for a change that has already happened. This was the cause of most missed banners in the first full run.
  - **It fires once the change has finished drawing**: when the screen has been quiet for `settle_ms`, or 400 ms after the change at most.
  - **An early `done` is refused.** In 2 of 6 trials the model looked at the banner, replied `done` and stopped one step short of clicking. A call woken by the watch that replies `done` without acting has broken the instruction "never `done` before Y". So the thinker asks again, at most twice, saying exactly that: no action has been carried out; act if the condition is met, otherwise reply `watch`.
- **Simple commands skip the model.** An unambiguous "click approve" resolves through the accessibility index with no model call.
- **The connection stays warm for free.** After 45 s of idleness the client sends a metadata request (`models.get`). It keeps the HTTP/2 connection open, and costs no tokens and no generate quota.
- **The prompt is cache-friendly.** The static system prompt comes first, so Gemini's implicit prefix caching applies.

## Component choices

Each choice is the production-grade option for this machine: Windows 11, i5-1240P, 16 GB, 1920×1080 at 125 % scaling. Alternatives were measured where it mattered ([bench/asr_bench.py](bench/asr_bench.py), [bench/micro.py](bench/micro.py)).

| Component | Choice | Why (and what it replaced) |
|---|---|---|
| Screen capture | DXGI Desktop Duplication (`dxcam`), `mss` fallback | GPU-side copy. Frames only on change. 3.7 ms vs 41 ms for GDI. |
| Change detection | tile diff on 1/4-scale gray | Under 1 ms. Says *where* the screen changed, not just whether. |
| VAD | Silero VAD v5 on onnxruntime | Industry default for voice agents. 0.14 ms per 32 ms window. |
| Speech recognition | NVIDIA Parakeet TDT 110M (int8, sherpa-onnx), re-decoded incrementally | Measured against the alternatives (below). 55 ms final decode, 6/6 correct, punctuated output. |
| End of turn | Smart Turn v3.2 (ONNX) + text gate | Semantic and audio-native, instead of a fixed silence timer. Commits ~200 ms after the last word, vs 500–700 ms for a timer. |
| Model | Gemini 3.5 Flash-Lite, minimal thinking, streamed | Fast, cheap ($0.30 per million input tokens), natively trained to point in [y, x] 0–1000 space. The same model runs in every benchmark row. |
| Transport | One persistent HTTP/2 client (httpx), pre-warmed, kept warm with metadata pings | No TCP or TLS handshake on the critical path. The pings (`models.get`) cost no tokens and no generate quota. |
| Quota | Client-side request budget ([think/budget.py](src/freefall/think/budget.py)) | The free tier allows 15 generate requests per minute per model. Required calls wait for a slot; speculation and hedges only spend spare slots, so they never delay a real call. Transient 503/429 errors are retried before the first token. |
| Output format | One command per line (`click [y, x] label`, `type …`, `key …`, `wait`, `watch [box]`, `done`) | Fewer tokens than JSON or tool calls. A newline means the command is complete, so it runs while the rest is still generating. |
| Grounding aid | Windows UI Automation index (comtypes, CacheRequest, FindAllBuildCache) | Exact element names and bounds at zero inference cost. Enables `click #id` re-resolution and the local fast path. |
| Input | Win32 SendInput via ctypes, per-monitor DPI awareness v2 | No artificial delays (pyautogui adds 100 ms by default). Unicode typing. Capture and input share physical pixels. |
| Telemetry | spans and instants → Chrome Trace JSON (Perfetto) | One event stream feeds the HUD, the CLI, traces and the benchmark. |

**Why not a streaming ASR?** The plan was NVIDIA's Nemotron 3.5 streaming model (cache-aware, 160 ms chunks). On this CPU it needed 133 ms of compute per 160 ms chunk, a real-time factor of 0.83. It fell behind under load, and its final transcript arrived 353 ms after speech ended. The Kroko streaming zipformer was lighter, but its endpointing delayed the final text to 907 ms. Re-decoding the whole utterance with Parakeet takes 55 ms. It runs on a worker thread every 250 ms while the user speaks, and once more the moment a pause begins, overlapping the wait for the turn check. The text is final as soon as the turn is.

**Smart Turn on CPU.** The model expects Whisper log-mel features over 8 s of left-padded audio. Naive feature extraction took 43 ms. The padding frames are constant, so they are computed once and cached. Features now take 7.5 ms, verified against the reference Hugging Face extractor to within 6e-6 ([hear/turn.py](src/freefall/hear/turn.py)).

## The command language

The model replies with plain lines, one command each:

```
click [412, 655] Approve
type invoices\n
watch [700, 560, 1000, 1000]
done
```

- Points use Gemini's native convention: [y, x] on a 0–1000 grid over the screenshot.
- `LineParser` ([act/commands.py](src/freefall/act/commands.py)) turns each completed line into a `Command` the moment its newline arrives.
- Every reply must end with `done`, `wait` (the screen is about to change; send a new screenshot) or `watch` (call again when this region changes). If a stream ends without one, the executor asks for a replan.
- The full prompt is in [think/prompt.py](src/freefall/think/prompt.py). The static part goes first for prefix caching. The image goes before the per-call text, which follows Google's guidance for Gemini.

## Safety

- **Shift+Esc** stops the current task immediately and flushes queued commands.
- Speculative commands never run before commit, and the grace window and barge-in hold protect against acting on half a sentence.
- Stale targets are dropped and replanned, never clicked.
- **The HUD** (live transcript, last action, "last word → action" latency) is click-through and never takes focus.
  - By default it is excluded from capture (`WDA_EXCLUDEFROMCAPTURE`), so the agent sees what's underneath it.
  - With `--hud-recordable`, screen recorders can see it, and the observer paints its rectangle flat in every frame. The agent still never sees, diffs or sends its own overlay.
- **`--dry-run`** runs everything except the mouse and keyboard.

## Observability

- `core/telemetry.py` records spans and instants with `perf_counter` timestamps. Each event goes to a "track": observe, hear, infer or execute.
- The same event stream drives the CLI output, the HUD and the benchmark scoring, and is exported as a Chrome Trace for Perfetto.
- The benchmark computes latency from these events and from ground truth reported by the arena page:
  - the **last spoken word** is the instant the virtual microphone played the last voiced sample;
  - the **first action** is the timestamp of the first SendInput call.

## Code map

```
src/freefall/
  agent.py            wires the four loops; failsafe; keepalive
  baseline.py         the traditional sequential loop (benchmark baseline)
  cli.py              freefall run / freefall doctor
  config.py           every optimization is a flag (the ablation ladder flips them one at a time)
  hud.py              status overlay
  task.py             one instruction's lifecycle
  core/               LatestSlot, telemetry, Win32 helpers
  perception/         capture (DXGI/GDI), tile diff, Frame, observer thread, UI Automation index
  hear/               mic and virtual mic, Silero VAD, Parakeet ASR, Smart Turn, hearing state machine, intent tracker
  think/              prompt, Gemini streaming client (warm-up, keepalive, hedging), thinker, fake model for tests
  act/                command parser, guard, executor, SendInput
bench/                arena page + harness, hearing / ASR / micro benchmarks, TTS, report generator
tests/                unit tests and full-pipeline tests (synthetic screen, scripted model, dry run)
```

## Limitations and next steps

- **Platform.** Windows only (DXGI, UI Automation, SendInput). Primary monitor only.
- **Hesitations.** A pause of 600–700 ms in the middle of a phrase can still end the turn early. Utterance stitching recovers at the agent level, but it costs one extra model call.
- **Voices.** The benchmark speech is synthesized (Windows SAPI voices) so every agent hears identical audio. Real voices vary more.
- **Fast path scope.** The fast path only handles a single unambiguous "click X". Everything else goes through the model.
- **Not built yet.**
  - A WebRTC edge/brain split, where the screen and mic come from a browser and actions return over a data channel. The local DXGI path was kept as the default because it adds no encode or jitter buffer.
  - Hedged requests are implemented (`hedge_ms`) but off by default.
