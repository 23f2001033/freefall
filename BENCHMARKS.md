# Benchmarks

The comparison runs Freefall against the traditional sequential computer-use loop on the same machine. Both use the same model, prompt, screenshot size, speech recognizer and input code, and every run hears identical audio. Only the pipeline differs.

> **Status:** the component and pipeline results below are final. The end-to-end sections marked ⏳ fill in from the real-model arena runs (`python -m bench.run`, then `python -m bench.report`).

## Summary

⏳ *Headline: last spoken word → first action, traditional vs Freefall, p50 / p90, success rate, cost per task.*

## Setup

| | |
|---|---|
| Machine | Windows 11, Intel Core i5-1240P (4P + 8E cores, 16 threads), 16 GB RAM, 1920×1080 at 125 % scaling |
| Model | `gemini-3.5-flash-lite`, minimal thinking, medium media resolution, JPEG 1280 px q80, ≤256 output tokens: **identical for both agents** |
| Network | consumer broadband in India to the Gemini API. One persistent HTTP/2 connection per agent, warmed at start |
| Speech | utterances synthesized once with Windows SAPI voices, streamed in real time through each agent's own hearing pipeline via a virtual microphone |
| Speech models | Silero VAD v5, Parakeet TDT 110M (int8), Smart Turn v3.2 (int8), all on the CPU |
| Screen | the arena ([bench/arena/index.html](bench/arena/index.html)): seeded, randomized layouts in a fullscreen Edge window, with ground truth reported over a WebSocket |

**Latency** is measured from the **last spoken word** to the **first input event** sent to the OS:
- the **last spoken word** is the instant the virtual microphone plays the last voiced sample of the utterance;
- the **first input event** is the timestamp of the first SendInput call.

This is the delay a user feels between finishing a sentence and seeing the pointer move. Task time (until the arena confirms the right click or search) and cost are reported alongside.

**What the traditional loop is** ([baseline.py](src/freefall/baseline.py)):
- end of turn after 500 ms of silence (the OpenAI Realtime server-VAD default), then a batch transcription;
- a GDI screenshot taken on demand, encoded on the critical path;
- a non-streaming model call; every command in the reply executed in order, with a 0.5 s "let the UI update" pause after each action;
- repeat until the model says `done`;
- for "when X appears" tasks, it keeps re-asking the model.

It shares none of Freefall's optimizations, and nothing about it is artificially slowed.

## End-to-end results ⏳

*Scenarios, 6 trials each, traditional vs Freefall:*
- **click**: click a named button; half the trials have a same-label decoy in another color, so vision is required;
- **moving**: the layout shifts 110 px down 120 ms after the model request goes out (Q2). Every trial has a same-label decoy in another colour, so the accessibility fast path cannot skip the model and the shift always lands mid-generation;
- **correction**: "click X, no wait, click Y" (Q3);
- **type**: "search for …", which needs a click, typing and Enter;
- **react**: "when the update banner appears, click dismiss", with reaction time measured from the banner appearing.

## Ablation ladder ⏳

*Click scenario. One optimization switched on per row, everything else fixed: traditional → +streaming → +live perception → +Smart Turn → +speculation → +accessibility (full).*

## Q1–Q4: evidence

| Question | Mechanism | Evidence |
|---|---|---|
| Q1 backpressure | DXGI frames only on change, tile diff, single-slot mailbox, pre-encode on settle | One frame in flight by construction. Idle run: frames delivered vs published vs sent ⏳ |
| Q2 UI changes mid-generation | guard: same / re-localize / stale + replan, live UIA re-resolution | *moving* scenario: wrong clicks and relocations ⏳. Guard accuracy on a real screenshot (below) |
| Q3 mid-sentence change | text gate + Smart Turn, word-exact speculation, barge-in hold, supersede, grace window, stitching | *correction* scenario ⏳. End-of-turn results (below) |
| Q4 awareness without credits | local perception and hearing, event-driven calls, local `watch`, fast path | idle and watch runs ⏳. Idle CPU (below) |

## Component results

### End of turn

Twelve commands, two repeats each, identical audio for both modes ([bench/hearing_bench.py](bench/hearing_bench.py)). The set deliberately includes three hard cases:
- mid-phrase hesitations of 600–700 ms ("click the… archive button");
- a spoken correction;
- a conditional with a comma pause ("when the update banner appears, click dismiss").

| End-of-turn detection | Last word → commit p50 | p90 | Correct transcript, one commit | Premature commits |
|---|---|---|---|---|
| Fixed 500 ms silence (traditional) | 630 ms | 700 ms | 22/24 | 2 |
| Smart Turn v3.2 + text gate (Freefall) | 234 ms | 303 ms | 20/24 | 4 |

![End of turn](docs/img/hearing.png)

Smart Turn commits about 400 ms sooner.
- **Where it errs.** Its four premature commits are the 600–700 ms hesitations and the correction. In those cases the audio model hears a finished sentence, and the recognizer "completes" the fragment with an invented word, so the text gate cannot catch it.
- **How the agent recovers.** Stitching (the second half continues the first task if nothing has executed yet), the barge-in hold, and the 550 ms grace window together keep a premature commit from turning into a wrong action. The *correction* scenario measures this end to end.
- **What the fixed timer misses.** It does not commit early on a 600 ms hesitation, but it does on the 700 ms one.

### Speech recognizer choice

Six commands, same audio ([bench/asr_bench.py](bench/asr_bench.py)):

| Recognizer | Type | Compute | Final text after speech end | Correct |
|---|---|---|---|---|
| Nemotron 3.5 streaming 0.6B (160 ms chunks) | streaming | 133 ms per 160 ms chunk (RTF 0.83) | 353 ms | 6/6 |
| Kroko streaming zipformer | streaming | 58 ms per 160 ms chunk | 907 ms | 6/6 |
| Moonshine v2 base | offline, incremental re-decode | 69 ms per decode | at the pause | 6/6 |
| **Parakeet TDT 110M (chosen)** | offline, incremental re-decode | 55 ms per decode | at the pause | 6/6 |

The cache-aware streaming model was the original plan, but on this CPU it cannot keep up with real time under load. Re-decoding the whole utterance with Parakeet is cheaper, and the decode at the start of a pause overlaps the wait for the turn check.

### Pipeline overhead with a scripted model

This bench separates the pipeline's own share from the model's ([bench/pipeline_bench.py](bench/pipeline_bench.py)). It is headless:
- the real speech pipeline runs on the same synthesized commands;
- a synthetic screen, accessibility off, dry-run execution;
- a scripted model that sends its first token exactly 450 ms after the request.

| Config | Last word → commit p50 | Last word → first dispatch p50 | p90 | Speculation adopted | Model calls / command (cancelled) |
|---|---|---|---|---|---|
| full, before the hearing rework | 208 ms | 608 ms | 720 ms | 13/16 | 3.31 (2.06) |
| no speculation, before | 220 ms | 734 ms | 1,082 ms | 0/16 | 1.12 (0.00) |
| **full, after** | 189 ms | **569 ms** | 715 ms | 13/16 | **2.56 (1.44)** |
| no speculation, after | 269 ms | 809 ms | 1,076 ms | 0/16 | 1.12 (0.00) |

The hearing rework moved partial decodes to a worker thread, decodes at the start of a pause, and stopped speculating on unfinished text.
- **Speculation** hides 126 ms (before the rework) to 240 ms (after) at p50, and about 360 ms at p90, with a 450 ms model.
- **Its cost:** cancelled speculative calls still pay for their input tokens, about 1.4 extra calls per command. At roughly 1k input tokens per call that is an estimated $0.0005 per command; the arena runs report measured tokens.
- **What remains** above the 450 ms model time is mostly end of turn and the grace window. With speculation, the model's time is partly hidden behind the user's last words.

The "no speculation, after" commit median (269 ms) ran while another workload competed for the CPU. A clean re-run is pending.

### Per-stage costs

[bench/micro.py](bench/micro.py), p50 on this machine:

| Stage | p50 | p90 | Used by |
|---|---|---|---|
| Screenshot, GDI (what pyautogui/mss do) | 41.0 ms | 49.1 ms | traditional |
| Screenshot, DXGI desktop duplication (new frame) | 3.7 ms | 4.7 ms | Freefall |
| Downscale 1080p to 1/4 gray | 1.8 ms | 2.4 ms | Freefall |
| Tile diff (16×16 tiles) | 0.4 ms | 0.4 ms | Freefall |
| PNG encode, full resolution | 15.2 ms | 22.5 ms | – |
| JPEG encode, 1280 px q80 (70 KB) | 6.1 ms | 7.7 ms | both (pre-encoded on settle in Freefall) |
| Guard, target unchanged | ~0.1 ms | | Freefall |
| Guard, target moved 110 px and re-localized | 3.8 ms | 4.3 ms | Freefall |
| Silero VAD, one 32 ms window | 0.14 ms | 0.37 ms | both |
| Smart Turn v3.2 check (features 7.5 ms + inference) | 42.9 ms | 48.7 ms | Freefall |
| Parakeet decode, 2 s utterance | 80 ms | 83 ms | both |
| SendInput dispatch | 0.15 ms | 0.23 ms | both |

**Guard accuracy on a real screenshot** (40 textured points, three shifts):
- **Shifted targets:** 37–39 of 40 were followed to exactly the right offset at each shift. Shifts were 110 px down, 37 px up, and 23 px down / 41 px left.
- **Unchanged verdicts:** the remaining points sat on repetitive code-editor text that looks the same after the shift, so the guard correctly said "unchanged".
- **Vanished targets:** all 40 were marked stale and replanned.

**Same-label decoy next to the target** (80 synthetic layouts, 110 px shift, decoy directly beside, above or below):
- **Before the colour tie-break:** 54 of 80 were followed. The other 26 were marked ambiguous and replanned. That was safe, but each cost another model call.
- **After:** all 80 were followed to the right button.
- On a rendered text page (60 points, 110 px shift), 58 were followed, 2 were judged unchanged, and none went to a wrong spot.

Re-localization went from 13–17 ms with an exhaustive search to about 5 ms with coarse-to-fine matching.

**Idle CPU.** Freefall's awareness loops use about 25 % of one core on a busy screen (a ticking clock and a rotating banner), with zero model calls. Before the fix, OpenCV's thread pool busy-waited after every call and the agent used 57 %.

## Caveats

- **Synthetic voices.** SAPI voices are cleaner and more regular than people. The end-of-turn and recognition numbers are best-case for audio quality, and the *same* audio is used for both agents.
- **One machine, one network.** Model latency depends on the network path and on Google's load at the time, so the percentiles are reported, not just the median.
- **Fast path reported separately.** "Click approve" resolved through the accessibility tree never calls the model. Trial rows record whether the fast path was used, so model-path latency can be read on its own.
- **The arena is a web page.** Real applications vary more, but the same mechanisms apply. The agent uses the screen and UI Automation, nothing arena-specific.
