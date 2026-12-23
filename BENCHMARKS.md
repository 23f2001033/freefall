# Benchmarks

The comparison runs Freefall against the traditional sequential computer-use loop on the same machine. Both use the same model, prompt, screenshot size, speech recognizer and input code, and every run hears identical audio. Only the pipeline differs.

All numbers below come from one full run on 24 December 2026, 02:50–03:55 IST (`python -m bench.all`), plus the re-run of the two waiting scenarios described under *Waiting for a condition*. Raw rows are in [bench/results/](bench/results/), and every trial also writes a timeline that opens in Perfetto.

## Summary

**Freefall completed every trial (33 of 33 across all scenarios) and the traditional loop 27 of 33. Freefall's median from last word to first action was 28 % lower, it never clicked a target that had moved, and it waited for a banner with 1 model call instead of 8.**

| Last word → first action | Traditional | Freefall |
|---|---|---|
| Successful trials (click, moving, correction, type) | 18/24 | **24/24** |
| p50 | 2,230 ms | **1,609 ms** |
| p90 | 3,018 ms | 4,910 ms |
| Under 1 s | 0/18 | 3/24 |
| Clicks off target when the layout moves mid-generation | 5 in 6 trials | **0 in 6** |
| Model request sent, relative to the last word (p50) | +708 ms | **−605 ms** (before you finish) |
| End of turn, same audio (p50) | 639 ms | **264 ms** |
| Calls while waiting 20 s for a banner (p50) | 8 | **1** |
| Reaction, banner appears → click (p50, react scenario) | 4,353 ms | **2,697 ms** |
| Cost per 1,000 tasks (click, moving, correction, type) | $0.36 | $0.41 |

**Read this with the model's own speed in mind.** The run used a free-tier key during US peak hours.
- **Model time dominated.** Gemini's time to the first command ranged from about 1 s to 7 s on near-identical requests. No pipeline can push an action below the model's own time, so "under 1 s" was reached only when the model was skipped (the accessibility fast path) or answered quickly. Hence the long p90 tail: it is the slowest model responses, which both agents see.
- **What the pipeline controls**, it cut sharply. The request leaves 605 ms *before* the last word instead of 708 ms after it, so about 1.3 s of the delay is gone before the model even starts. With a model that answers in 450 ms (scripted, below) the first action lands 644 ms after the last word.
- **The free tier allows 15 requests per minute.** Freefall makes 2–3 calls per command (speculation), so trials were paced to stay under the quota, and no request was rejected (zero 429 errors in the end-to-end runs).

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

## End-to-end results

Six trials per scenario per agent:
- **click**: click a named button; half the trials have a same-label decoy in another colour, so vision is required;
- **moving**: the layout shifts 110 px down 120 ms after the model request goes out (Q2). Every trial has a same-label decoy in another colour, so the accessibility fast path cannot skip the model and the shift always lands mid-generation;
- **correction**: "click X, no wait, click Y" (Q3);
- **type**: "search for …", which needs a click, typing and Enter;
- **react**: "when the update banner appears, click dismiss", with the banner appearing 3 s after the instruction.

| Scenario | Agent | Success | Last word → first action p50 | p90 | Under 1 s | Model calls / trial | Clicks off target | $ / 1k tasks |
|---|---|---|---|---|---|---|---|---|
| click | Traditional | 6/6 | 2,326 ms | 2,837 ms | 0/6 | 1.0 | 0 | $0.36 |
| click | **Freefall** | 6/6 | **1,141 ms** | 3,734 ms | 3/6 | 2.5 | 0 | $0.24 |
| moving | Traditional | **0/6** | – | – | – | 1.0 | **5** | $0.36 |
| moving | **Freefall** | **6/6** | 1,411 ms | 3,369 ms | 0/6 | 3.3 | 0 | $0.46 |
| correction | Traditional | 6/6 | 2,520 ms | 2,880 ms | 0/6 | 1.0 | 0 | $0.36 |
| correction | **Freefall** | 6/6 | **1,662 ms** | 4,890 ms | 0/6 | 3.2 | 0 | $0.47 |
| type | Traditional | 6/6 | **1,971 ms** | 4,042 ms | 0/6 | 1.0 | 0 | $0.37 |
| type | Freefall | 6/6 | 2,944 ms | 5,122 ms | 0/6 | 2.2 | 0 | $0.47 |
| react | Traditional | 6/6 | 4,353 ms * | 6,553 ms | 0/6 | 2.5 | 0 | $0.96 |
| react | **Freefall** | 6/6 | **2,697 ms** * | 4,793 ms | 0/6 | 2.7 | 0 | $1.18 |

\* For *react* the time runs from the banner appearing to the click, not from the last word.

![Last word to first action](docs/img/latency.png)

![Where the time goes](docs/img/breakdown.png)

What the rows show:
- **click.** Half of Freefall's trials skipped the model through the accessibility index (about 600 ms, most of it the 550 ms safety window). The others waited for the model like the traditional loop, but sent the request before the last word.
- **moving.** The traditional loop clicked where the button *had been*. Four clicks hit whatever control had moved into that spot and one hit empty space; in the sixth trial no click reached the page. Freefall's guard compared the target patch with the live screen, found it 110 px lower, and the colour tie-break picked the right one of the two same-label buttons: 6/6 correct, no extra model call.
- **correction.** Both agents clicked the corrected target in all trials. Freefall never fired on "X" before the correction arrived: the 550 ms window and barge-in hold covered the comma pause.
- **type.** Freefall was slower here. Three of its six model replies took 4.8–5.9 s (the other three 1.5–1.7 s), while the traditional loop's whole cycle took 2.0 s at the median. Freefall still sent its request earlier in every trial (−460 to +72 ms against +634 to +736 ms). Six trials of a model whose latency varies by 7× is too few to separate the agents on this scenario; we report it as measured.
- **react.** Freefall reacted 1.7 s sooner at the median. It answers `watch` and waits locally, then makes one call when the banner is drawn. The traditional loop has to finish a screenshot-and-ask cycle that happens to straddle the banner.
- **Cost.** Freefall pays for cancelled speculative calls: about 14 % more per task on click, moving, correction and type together, and 23 % more on react because of the re-ask described below. On click it was cheaper, because the fast path made no model call at all.

## Ablation ladder

Click scenario, six trials per row. One optimization is switched on per row, everything else fixed. The second column is the pipeline's own contribution and does not depend on how fast the model happened to be: when the model request left, relative to the last word.

| Configuration (cumulative) | Model request sent after the last word (p50) | Last word → commit p50 | Last word → first action p50 | p90 |
|---|---|---|---|---|
| traditional (500 ms silence, batch ASR, GDI screenshot, full reply) | +684 ms | 622 ms | 1,882 ms | 2,941 ms |
| + streaming reply | +679 ms | 614 ms | 1,688 ms | 4,512 ms |
| + live perception (DXGI, pre-encoded frame) | +615 ms | 614 ms | 2,680 ms | 4,696 ms |
| + Smart Turn end of turn | +221 ms | 221 ms | 1,461 ms | 3,789 ms |
| + speculation | **−334 ms** | 227 ms | 1,265 ms | 2,137 ms |
| + accessibility fast path (full Freefall) | −346 ms (3 of 6 made no call) | 223 ms | **830 ms** | 2,172 ms |

![Ablation ladder](docs/img/ladder.png)

- **Each step moves the request earlier.** Live perception removes the on-demand screenshot and encode (about 60 ms). Smart Turn removes about 400 ms of silence waiting. Speculation starts the call about 550 ms before the turn even commits.
- **The last column is noisy, and it is the model.** "+live perception" is slower than "+streaming" only because the model happened to be slower in those six trials (model time p50 2.1 s vs 1.0 s). The request column shows that the pipeline itself got faster at every step.

## Waiting for a condition (watch)

"When the update banner appears, click dismiss" on a busy screen (a ticking clock and a rotating promo), with the banner appearing 20 s after the instruction. Three trials per agent.

| Agent | Success | Model calls while waiting (p50) | Calls per minute of waiting | Reaction: banner → click p50 | Tokens / trial | $ / hour of waiting |
|---|---|---|---|---|---|---|
| Traditional | 3/3 | 8 | 24 | 5,154 ms | 10,048 | $0.56 |
| **Freefall** | 3/3 | **1** | **3** | **2,926 ms** | 3,912 | **$0.08** |

The traditional loop keeps asking the model "has it appeared yet?", about once every 2.5 s, so it pays for every second of waiting and still reacts only when its next cycle comes round. Freefall asks once, answers `watch`, and lets the local tile diff detect the banner.

**These two scenarios were re-run after fixing two bugs they exposed.** In the first full run Freefall passed only 2 of 6 *react* and 1 of 3 *watch* trials. The traces showed:
1. **A watch armed too late.** On a slow reply (4–5 s), the banner was already on screen when the model's `watch` arrived. The watch compared new frames with the screen at that moment, so it waited for a change that had already happened. The baseline is now the frame the model looked at.
2. **The model stopping one step short.** Woken by the watch, the model often looked at the banner and replied `done` without clicking. Such a `done` is now refused, and the model is asked once more with a note saying no action has been carried out yet. In the final runs this happened in 6 of the 9 watch-woken calls, and every re-ask produced the click. It costs one extra call, which is why Freefall's *react* cost per task is higher.

Both agents' *react* and *watch* rows above come from the re-runs (the traditional loop was re-run too, on the same night, and passed 6/6 and 3/3, against 5/6 and 3/3 in the first run). Everything else is from the first full run.

## Q1–Q4: evidence

| Question | Mechanism | Evidence |
|---|---|---|
| Q1: 30 FPS screen, 2 FPS model | DXGI frames only on change, tile diff, single-slot mailbox, pre-encode on settle | One frame in flight by construction. Idle minute: 240 changed frames published, 0 model calls. The model always gets the newest frame (frame age at request is logged per call) |
| Q2: UI changes mid-generation | guard: same / re-localize / stale + replan, colour tie-break, live UIA re-resolution | *moving*: Freefall 6/6 with 0 clicks off target, traditional 0/6 with 5 |
| Q3: instruction changes mid-sentence | text gate + Smart Turn, word-exact speculation, barge-in hold, supersede, 550 ms window, stitching | *correction*: 6/6 for Freefall, never acted on the first target. End-of-turn tests below |
| Q4: awareness without burning credits | local perception and hearing, event-driven calls, local `watch`, fast path, free keepalive pings | Idle: 0 calls per minute for both. Waiting for a banner: 1 call instead of 8. The click fast path made 0 calls in half the trials |

## Component results

### End of turn

Twelve commands, three repeats each, identical audio for both modes ([bench/hearing_bench.py](bench/hearing_bench.py)). The set deliberately includes three hard cases:
- mid-phrase hesitations of 600–700 ms ("click the… archive button");
- a spoken correction ("click the red one, no wait, the green one");
- a conditional with a comma pause ("when the update banner appears, click dismiss").

| End-of-turn detection | Last word → commit p50 | p90 | Correct transcript, one commit | Premature commits |
|---|---|---|---|---|
| Fixed 500 ms silence (traditional) | 639 ms | 692 ms | 33/36 | 3 |
| Smart Turn v3.2 + text gate (Freefall) | **264 ms** | **372 ms** | 33/36 | 3 |

![End of turn](docs/img/hearing.png)

Smart Turn commits about 375 ms sooner with the same accuracy.
- **Where each errs.** The fixed timer cut all three "open the… reports tab" utterances at the 700 ms hesitation. Smart Turn split the spoken correction twice and one 600 ms hesitation once: the audio sounds finished there, and the recognizer "completes" the fragment, so the text gate cannot catch it.
- **How the agent recovers.** Stitching (the second half continues the first task if nothing has executed yet), the barge-in hold, and the 550 ms window together keep a premature commit from turning into a wrong action. The *correction* scenario measures this end to end: 6/6, no click on the first target.
- **The comma pause is handled by text, not timing.** "When the update banner appears," ends in a comma and is only a condition, so the text gate refuses to commit there however confident the audio model is.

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
| **full (final run, 550 ms window)** | 292 ms | **644 ms** | 802 ms | 14/16 | 2.69 (1.56) |
| no speculation (final run) | 274 ms | 800 ms | 978 ms | 0/16 | 1.12 (0.00) |
| full, earlier run (200 ms window) | 189 ms | 569 ms | 715 ms | 13/16 | 2.56 (1.44) |
| no speculation, earlier run | 269 ms | 809 ms | 1,076 ms | 0/16 | 1.12 (0.00) |

- **Speculation hides about 156 ms at p50 and 176 ms at p90** with a 450 ms model. In the earlier run it hid 240 ms; the difference is the safety window, raised from 200 to 550 ms after the real-model pilot. With a fast model, that window is now the floor of the first action.
- **Why 550 ms.** The synthesized voices pause 360–440 ms at a comma, and noticing resumed speech takes about 60 ms. With 200 ms, the pilot clicked "Filter" in "click filter, no wait, click export" before the correction arrived.
- **Its cost:** cancelled speculative calls still pay for their input tokens, about 1.5 extra calls per command. Measured in the arena: 1,284 tokens per task against 1,089 for the traditional loop, $0.41 against $0.36 per 1,000 tasks.
- **What remains** above the model time is end of turn and the safety window. With speculation, part of the model's time is hidden behind the user's last words.

### Per-stage costs

[bench/micro.py](bench/micro.py), on this machine. Two runs are shown. During the final run the laptop's NVIDIA GPU had crashed ("GPU is lost" until a reboot), and CPU-bound stages ran up to twice as slow, so the earlier run is the fairer picture of the code and the final run is what the end-to-end numbers above ran on.

| Stage | p50, earlier run | p50, final run | Used by |
|---|---|---|---|
| Screenshot, GDI (what pyautogui/mss do) | 41.0 ms | 48.8 ms | traditional |
| Screenshot, DXGI desktop duplication (new frame) | 3.7 ms | 3.6 ms | Freefall |
| Downscale 1080p to 1/4 gray | 1.8 ms | 2.0 ms | Freefall |
| Tile diff (16×16 tiles) | 0.4 ms | 0.9 ms | Freefall |
| PNG encode, full resolution | 15.2 ms | 32.9 ms | – |
| JPEG encode, 1280 px q80 | 6.1 ms | 5.9 ms | both (pre-encoded on settle in Freefall) |
| Guard, target unchanged | ~0.1 ms | 2.3 ms | Freefall |
| Guard, target moved 110 px and re-localized | 3.8 ms | 5.2 ms | Freefall |
| Guard, target vanished (stale) | – | 5.2 ms | Freefall |
| Silero VAD, one 32 ms window | 0.14 ms | 0.27 ms | both |
| Smart Turn v3.2 check (features + inference) | 42.9 ms | 77.8 ms | Freefall |
| Parakeet decode, 2 s utterance | 80 ms | 115 ms | both |
| SendInput dispatch | 0.15 ms | 0.44 ms | both |

Every stage on Freefall's critical path stays far below the model's time. The final run's 2.3 ms for an unchanged target includes copying a full 1080p test frame inside the timed call; the check itself is one small crop and one difference.

**Guard accuracy on a real screenshot** (40 textured points, three shifts):
- **Shifted targets:** 37–39 of 40 were followed to exactly the right offset at each shift. Shifts were 110 px down, 37 px up, and 23 px down / 41 px left.
- **Unchanged verdicts:** the remaining points sat on repetitive code-editor text that looks the same after the shift, so the guard correctly said "unchanged".
- **Vanished targets:** all 40 were marked stale and replanned.

**Same-label decoy next to the target** (80 synthetic layouts, 110 px shift, decoy directly beside, above or below):
- **Before the colour tie-break:** 54 of 80 were followed. The other 26 were marked ambiguous and replanned. That was safe, but each cost another model call.
- **After:** all 80 were followed to the right button.
- On a rendered text page (60 points, 110 px shift), 58 were followed, 2 were judged unchanged, and none went to a wrong spot.

Re-localization went from 13–17 ms with an exhaustive search to about 5 ms with coarse-to-fine matching.

**Idle CPU.** Freefall's awareness loops used about 25 % of one core on a busy screen (a ticking clock and a rotating banner), with zero model calls. Before the fix, OpenCV's thread pool busy-waited after every call and the agent used 57 %. In the final run's idle minute the figure was 49 % (240 changed frames, 0 calls), on the machine with the crashed GPU where every stage above ran slower. The traditional loop uses 4 % because it does nothing between commands: it does not see or hear anything until you finish speaking.

## Caveats

- **Synthetic voices.** SAPI voices are cleaner and more regular than people. The end-of-turn and recognition numbers are best-case for audio quality, and the *same* audio is used for both agents.
- **One machine, one network.** Model latency depends on the network path and on Google's load at the time, so the percentiles are reported, not just the median.
- **Speculation may slow the model a little on a busy free tier.** In the ablation ladder, the model's median time to its first command was 1.2 s without speculation and 1.9 s with it (six trials each). Speculation sends overlapping calls in short bursts, and a loaded free tier may queue them. The net effect was still positive (1,461 → 1,265 ms at the median), but a paid tier is the place to measure this properly.
- **Fast path reported separately.** "Click approve" resolved through the accessibility tree never calls the model. Trial rows record whether the fast path was used, so model-path latency can be read on its own.
- **The arena is a web page.** Real applications vary more, but the same mechanisms apply. The agent uses the screen and UI Automation, nothing arena-specific.
