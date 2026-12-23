// Builds docs/Freefall-Challenges-and-Solutions.docx.   cd docs/challenges && npm install && node build.js
// Measured numbers live in numbers.json (null = not measured yet, rendered as "pending").
const fs = require("fs");
const path = require("path");
const { d, P, H1, H2, Bullet, Label, Table, Spacer, document, MUTED } = require("./lib");

const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const v = (x, unit = " ms") => (x === null || x === undefined ? "pending" : `${x}${unit}`);
const sv = (x) => (x === null || x === undefined ? "pending" : `${x > 0 ? "+" : x < 0 ? "\u2212" : ""}${Math.abs(x).toLocaleString("en-US")} ms`);

function challenge(title, problem, solution, result) {
  const out = [H2(title), Label("Problem", problem[0])];
  problem.slice(1).forEach((t) => out.push(P(t)));
  if (solution[0].startsWith("- ")) throw new Error(`"${title}": the solution needs a lead sentence before its bullets`);
  out.push(Label("Solution", solution[0]));
  solution.slice(1).forEach((t) => out.push(t.startsWith("- ") ? Bullet(t.slice(2)) : P(t)));
  if (result) out.push(Label("Result", result));
  return out;
}

const body = [
  new d.Paragraph({ style: "Title", children: [new d.TextRun("Freefall: challenges and solutions")] }),
  new d.Paragraph({
    children: [new d.TextRun({ text: `Scogo AI Internship Challenge  \u00B7  ${N.author}  \u00B7  ${N.date}`, color: MUTED })],
    spacing: { after: 240 },
  }),

  P(
    "The brief: build a computer-use agent that continuously sees the screen, listens to the user and acts in under a second, and benchmark it against the traditional sequential loop **without changing the model**. " +
      "Freefall is that agent, for Windows. Perception, hearing, inference and execution run as four concurrent loops over versioned shared state. " +
      `The model, ${N.model}, is the same in every comparison.`
  ),
  P(
    "This document covers the problems that took the most work, in the order the pipeline meets them. For each one: what went wrong or what made it hard, what I did about it, and what it measured afterwards. " +
      "ARCHITECTURE.md describes the design, and BENCHMARKS.md has the full results and methodology."
  ),
  Table(
    ["Headline", "Traditional loop", "Freefall"],
    [
      ["Successful trials (click, moving, correction, type)", v(N.e2e_traditional_success, ""), v(N.e2e_freefall_success, "")],
      ["Last spoken word \u2192 first action, p50 (real model)", v(N.e2e_traditional_p50_ms), v(N.e2e_freefall_p50_ms)],
      ["Last spoken word \u2192 first action, p90", v(N.e2e_traditional_p90_ms), v(N.e2e_freefall_p90_ms)],
      ["Actions within 1 s of the last word", v(N.e2e_traditional_under_1s, ""), v(N.e2e_freefall_under_1s, "")],
      ["Model request sent, relative to the last word (p50)", sv(N.e2e_traditional_request_p50_ms), sv(N.e2e_freefall_request_p50_ms)],
      ["Last word \u2192 end of turn detected, p50 (same audio)", v(N.commit_fixed_p50_ms), v(N.commit_smart_p50_ms)],
      ["Clicks off target when the layout moves mid-generation", v(N.moving_wrong_clicks_traditional, ""), v(N.moving_wrong_clicks_freefall, "")],
      ["Model calls while waiting 20 s for a banner", v(N.watch_calls_traditional, ""), v(N.watch_calls_freefall, "")],
    ],
    [4838, 2400, 2400]
  ),
  Spacer(),

  H1("1. The model is the slowest part, and it cannot be changed"),
  ...challenge(
    "Hiding model latency instead of reducing it",
    [
      "A vision-language model call with a screenshot takes hundreds of milliseconds before the first useful token, and the rules forbid swapping in a faster model. " +
        "In the traditional loop, every stage waits for the one before it: a silence timer, a screenshot, the full model reply, then the action. The latencies add up.",
    ],
    [
      "Change the pipeline around the model so that most of the model's time overlaps something the user is doing anyway:",
      "- **Speculate while the user speaks.** When a partial transcript has been stable for a moment and contains a command verb, start the model call on it. If the final words match exactly, adopt the call that is already running. If not, cancel it. Its commands are buffered, so speculation can cost tokens but can never cause a wrong action.",
      "- **Execute while the model streams.** The model answers one command per line (`click [y, x] label`, `type \u2026`, `key enter`, `done`). Each line runs the moment its newline arrives, not when the reply ends.",
      "- **Keep the frame ready.** The newest screenshot is already captured, and usually already JPEG-encoded, when a call starts.",
      "- **Skip the model when it is not needed.** An unambiguous \u201cclick approve\u201d resolves through the Windows accessibility tree with no model call.",
      "- **Warm transport.** One persistent HTTP/2 connection is opened at start-up and kept warm with pings that cost no tokens or quota, so no handshake lands on the critical path.",
    ],
    `With a scripted model fixed at 450 ms to first token, speculation alone moves the median from ${v(N.pipeline_dispatch_nospec_p50_ms)} to ${v(N.pipeline_dispatch_full_p50_ms)} after the last word. Real-model results are in BENCHMARKS.md.`
  ),

  H1("2. Knowing when the user has finished speaking"),
  ...challenge(
    "A silence timer is the biggest hidden cost",
    [
      "Every existing solution I studied decides the user has finished after a fixed silence, typically 350\u2013700 ms. Once the model is hidden, that timer becomes the largest part of the latency. " +
        "A shorter timer cuts people off mid-sentence, and a longer one makes every command feel slow.",
    ],
    [
      "Decide from meaning as well as silence. After 100 ms of silence, two checks run in parallel:",
      "- **Smart Turn v3.2**, a small audio model (8 MB, ONNX) that hears whether the intonation sounds finished;",
      "- the **final speech decode**, so the text is ready the moment the turn is.",
      "A text gate then vetoes obviously unfinished utterances. A second check at 450 ms lets a complete command through if the audio model is unsure, and after 1.2 s of silence the turn commits anyway.",
    ],
    `On identical audio, end of turn went from ${v(N.commit_fixed_p50_ms)} (500 ms timer plus decode) to ${v(N.commit_smart_p50_ms)} at the median after the last word.`
  ),
  ...challenge(
    "Smart Turn was too slow on a laptop CPU",
    [
      "The model expects Whisper log-mel features computed over 8 seconds of left-padded audio. A straightforward numpy implementation took 43 ms per check, on the critical path of every command.",
    ],
    [
      "Most of the 8 s window is padding, and the padding frames are identical every time, so I compute them once and cache them. I then checked the features against the reference Hugging Face extractor on ten clips.",
    ],
    "7.5 ms per check instead of 43 ms. The features match the reference to within 6e-6."
  ),
  ...challenge(
    "Premature commits in the middle of a sentence",
    [
      "Real speakers pause inside sentences: \u201cclick the\u2026 archive button\u201d, or \u201cwhen the update banner appears, click dismiss\u201d. " +
        "The audio model often rates such a pause as a finished turn, and the speech recogniser then \u201ccompletes\u201d the fragment with an invented word (\u201cOpen the room.\u201d for \u201cOpen the\u2026 reports tab\u201d).",
    ],
    [
      "Several independent layers, so no single one has to be perfect:",
      "- **Text gate.** An utterance is unfinished if it ends in a function word (\u201cclick the\u201d), ends in a comma, colon or dash (the recogniser punctuates), or is only a condition so far (\u201cwhen the update banner appears\u201d).",
      "- **No re-decoding of silence.** The words are decoded once when the pause starts, and both turn checks reuse that text. A re-decode of trailing silence was what produced the invented words.",
      "- **Barge-in hold.** The moment voice resumes, the executor is held, before any word is recognised.",
      "- **Grace window.** The first action of a task fires no earlier than 550 ms after the last word, so a too-early commit is caught while the user is still talking. It started at 200 ms; measured mid-sentence pauses of 360\u2013440 ms showed that was too short.",
      "- **Stitching.** If a hesitation still splits a command into two commits and nothing has executed yet, the second part continues the first instead of replacing it.",
    ],
    "The conditional instructions in the benchmark now commit exactly once. The remaining early commits come from deliberate 600\u2013700 ms mid-phrase pauses, and stitching recovers those at the agent level."
  ),

  H1("3. Speech recognition on a laptop CPU"),
  ...challenge(
    "The state-of-the-art streaming model could not keep up",
    [
      "The plan used NVIDIA Nemotron 3.5 streaming ASR, a cache-aware model with 160 ms chunks. On this i5-1240P it needed 133 ms of compute for every 160 ms of audio (real-time factor 0.83), so it fell behind under load. " +
        "Its final transcript arrived 353 ms after speech ended. A lighter streaming model (Kroko zipformer) kept up, but its endpointing delayed the final text to 907 ms.",
    ],
    [
      "Measure, then change course. I benchmarked four recognisers on the same commands (bench/asr_bench.py) and switched to **NVIDIA Parakeet TDT 110M**, an offline model that re-decodes the whole utterance in 55 ms. " +
        "It re-decodes every 250 ms while the user speaks, and once more the moment a pause begins. All decodes run on a dedicated worker thread, so the voice detector never waits for one.",
    ],
    "6/6 commands correct, punctuated output, and the final text is ready when the turn is declared complete."
  ),

  H1("4. 30 FPS of screen, about 2 model calls per second (Q1)"),
  ...challenge(
    "Backpressure without a queue",
    [
      "Queueing frames for a slow consumer grows memory and latency without bound, and the model ends up looking at the past.",
    ],
    [
      "Keep only the newest frame, and do work only when the screen changes:",
      "- **DXGI Desktop Duplication** returns a frame only when the desktop changed. A static screen costs nothing, and a grab takes 3.7 ms against 41 ms for a GDI screenshot.",
      "- Each new frame is downscaled and diffed in a 16\u00D716 tile grid in under 1 ms. It is published only if a tile changed, and the grid records **where** it changed.",
      "- Frames go into a **single-slot, versioned mailbox**. Publishing overwrites the value, and readers take the newest one or wait for a newer version. Nothing can back up.",
      "- When the screen settles, the newest frame is pre-encoded to JPEG (6 ms), so a model call never waits for encoding.",
    ],
    "Structurally bounded: one frame in flight, always the newest."
  ),

  H1("5. The screen changes while the model is generating (Q2)"),
  ...challenge(
    "Clicking coordinates that belong to an old screen",
    [
      "By the time a streamed `click` arrives, a banner may have pushed the layout down. The coordinates are then correct for a screen that no longer exists.",
    ],
    [
      "Every command remembers the frame the model looked at. Right before dispatch, the executor compares the patch around the target in that frame with the newest frame:",
      "- unchanged: click as planned;",
      "- changed: search for the patch nearby. If it is found unambiguously, the target moved, so click where it is now, with no extra model call;",
      "- not found, or two equally good matches: drop the command, cancel the rest of that model stream (it refers to the old screen too), and replan on a fresh frame.",
      "Accessibility-tree targets (`click #id`) are re-resolved against the live UI at execution time.",
    ],
    "On a real screenshot shifted by 110 px, 37\u201339 of 40 targets were followed to exactly the right offset, and vanished targets always replanned. Coarse-to-fine matching (half resolution first) brought the search from 13\u201317 ms down to about 4\u20135 ms."
  ),
  ...challenge(
    "A race that stalled the replan",
    [
      "A pipeline test caught it: when a target vanished, the replan was deferred while the invalidated stream was still running, and nothing woke the thinker afterwards. The task silently stopped.",
    ],
    [
      "A stale verdict now cancels that task's in-flight calls immediately, which also stops paying for their remaining tokens. The thinker is level-triggered: every call end and every cancellation pokes it, and it re-reads the whole state instead of reacting to one event.",
    ]
  ),
  ...challenge(
    "Two buttons with the same label",
    [
      "The guard searches in grayscale, and normalized correlation ignores fill colour. With a blue and a red Export button side by side, both matched equally well, so the guard called it ambiguous and replanned. That was safe, but it cost one more model call.",
    ],
    [
      "Grayscale still finds the candidates. When the best two score about the same, both are compared with the planned patch in full colour, and only a clear difference picks one. Two truly identical buttons still replan.",
    ],
    "With a decoy right beside the target and a 110 px shift, 80 of 80 targets were followed, up from 54 of 80. On a rendered text page, none went to a wrong spot."
  ),

  H1("6. The user changes the instruction mid-sentence (Q3)"),
  ...challenge(
    "Versioned intent and lossless commits",
    [
      "\u201cClick export \u2014 no wait, click archive.\u201d The agent must act on the final meaning, never on the half it heard first. " +
        "One subtle bug: a commit could be overwritten by the very next \u201cvoice\u201d state before the thinker saw it.",
    ],
    [
      "Every change of wording bumps a version, and every command carries its task. A new commit cancels the previous task, its streams and its queued commands. Speculation is adopted only on an exact word match. " +
        "Commits are now delivered as events that no later state can hide. Together with the barge-in hold and the grace window, nothing executes until the meaning is settled.",
    ]
  ),

  H1("7. Staying aware without burning credits (Q4)"),
  ...challenge(
    "Event-driven model calls",
    [
      "Polling the model to stay aware costs about two image calls per second, all day. Waiting for \u201cwhen X appears\u201d in a sequential loop means asking the model over and over.",
    ],
    [
      "Awareness is local; only decisions use the model:",
      "- Capture, change detection, voice detection, speech recognition, turn detection and the accessibility index all run on the device.",
      "- A model call happens only on an end of turn, a stable partial, a replan, or a watched region changing.",
      "- For \u201cwhen the banner appears, click dismiss\u201d, the model answers `watch [region]` and ends its turn. Local change detection decides when to call it again.",
    ],
    `Idle: zero model calls. Waiting 20 s for a banner on a busy screen: ${v(N.watch_calls_freefall, "")} calls for Freefall against ${v(N.watch_calls_traditional, "")} for the traditional loop.`
  ),
  ...challenge(
    "An idle agent was burning half a CPU core",
    [
      "Profiling the idle agent showed 57% of one core in use while nothing was happening. Per-thread CPU accounting traced it to OpenCV's internal thread pool: its workers busy-wait after every parallel call, and the observer calls OpenCV on every changed frame (a ticking clock is enough).",
    ],
    ["Turn off the pool's active waiting before OpenCV loads (OPENCV_THREAD_POOL_ACTIVE_WAIT_*=0). Blocking workers cost microseconds per call and nothing at idle."],
    `${v(N.idle_cpu_before_pct, "%")} \u2192 about ${v(N.idle_cpu_after_pct, "%")} of one core while idle, with no change in per-frame latency.`
  ),
  ...challenge(
    "Speculation has a price",
    [
      "Each newer partial transcript cancels the previous speculative call and starts a new one. Cancelled calls still pay for their input tokens.",
    ],
    [
      "Measured it instead of guessing (bench/pipeline_bench.py, scripted model, real speech pipeline). Speculation now skips obviously unfinished text, and decodes no longer stall the voice detector. " +
        "Together these cut model calls from 3.3 to 2.6 per command and moved the median dispatch earlier by about 40 ms. Cost per command is reported next to latency in BENCHMARKS.md.",
    ]
  ),

  H1("8. Windows realities"),
  ...challenge(
    "Pixels, overlays and focus",
    ["Several Windows details broke clicks or measurements in non-obvious ways."],
    [
      "One fix for each:",
      "- **DPI scaling.** At 125% scaling, the capture returned physical pixels while the input APIs expected logical ones, so every click landed off target. Fix: per-monitor DPI awareness v2 at process start, with physical pixels end to end.",
      "- **The overlay.** The status overlay must not appear in the agent's own screenshots, so it is excluded from capture. It also has to be click-through, otherwise a click aimed at whatever lay under it would hit the overlay. Excluded windows are invisible to screen recorders too, so a recordable mode keeps it visible and paints its rectangle flat in the agent's frames instead.",
      "- **Background throttling.** The benchmark browser throttled rendering when it was not in front, and the harness timed out. Fix: Chromium flags that disable occlusion throttling, a timer fallback, and bringing the window to the front.",
    ]
  ),

  H1("9. Making the benchmark fair and reproducible"),
  ...challenge(
    "Same audio, same model, real screen",
    [
      "Numbers from simulated models or desktops do not mean much, and a human speaker cannot repeat a sentence identically for both agents.",
    ],
    [
      "Ground truth from the page, identical audio for both agents, and one change at a time:",
      "- A local web arena with seeded, randomized layouts reports ground truth over a WebSocket: which button was clicked, what was searched.",
      "- Every utterance is synthesized once and streamed in real time through each agent's own hearing pipeline via a virtual microphone. The last-word timestamp is the exact instant the last voiced sample plays.",
      "- Both agents use the same model, prompt, image size, speech recogniser and input code. An ablation ladder switches on one optimisation at a time, so each mechanism's contribution is measured on its own.",
      "- The layout-shift test puts a same-label decoy in another colour on every layout. Without it, Freefall's accessibility fast path clicked without asking the model, so the shift never met a generating model and the test measured nothing.",
      "- Scoring bugs were fixed too. \u201cpopup\u201d against \u201cpop up\u201d was being counted as a recognition error.",
    ]
  ),

  H1("10. Running against the real model on a free key"),
  P(
    "The full benchmark ran on a free-tier Gemini key during US peak hours. The model's time to its first command varied from about 1 s to 7 s on near-identical requests, and it dominates every end-to-end number. " +
      "The pipeline cannot make the model faster, so the honest measure of the pipeline is what it controls: at the median, Freefall sent its request " +
      `${Math.abs(N.e2e_freefall_request_p50_ms)} ms before the last word, while the traditional loop sent it ${N.e2e_traditional_request_p50_ms} ms after. ` +
      "Running for real also exposed problems that no scripted model had."
  ),
  ...challenge(
    "Fifteen requests per minute",
    [
      "The free tier allows 15 generate requests per minute per model. Freefall makes two to three calls per command because of speculation, and a rejected request (HTTP 429) costs a round trip plus a retry delay of about a minute. The first pilot hit it within a few trials, and Google also returned 503 \u201chigh demand\u201d errors at peak.",
    ],
    [
      "A client-side request budget and retries that never cost an action:",
      "- A sliding 61-second window, shared by everything in the process that calls the same model. Required calls wait for a slot. Speculation and hedged requests only take a slot if three remain spare, so they never delay a real call.",
      "- 503, 500 and 429 responses are retried before the first token, with backoff, so a retry never repeats an action.",
      "- The connection is kept warm with metadata requests (`models.get`), which use no generate quota.",
      "- The benchmark waits for enough free slots before each trial, so neither agent is penalised by the other's calls.",
    ],
    "No request was rejected in the end-to-end runs."
  ),
  ...challenge(
    "Watching for a banner that had already appeared",
    [
      `The first full run failed 4 of 6 \u201cwhen the update banner appears, click dismiss\u201d trials. The timelines showed two separate causes. ` +
        "First, the model sometimes took 4\u20135 s to answer `watch`, and the banner appeared 3 s after the instruction. The watch compared later frames with the screen at the moment it was armed, so it waited for a change that had already happened. " +
        "Second, the model sometimes looked at the visible banner and replied `done` without clicking.",
    ],
    [
      "Two fixes in the thinker:",
      "- The watch's baseline is now the frame the model actually looked at. If the banner appeared while the model was answering, the watch fires at once.",
      "- A call woken by the watch that replies `done` without acting is refused. The thinker asks again, at most twice, saying what was wrong: no action has been carried out; act if the condition is met, otherwise reply `watch`.",
    ],
    `Freefall's react trials after both fixes: ${v(N.react_success_freefall, "")} (traditional: ${v(N.react_success_traditional, "")}).`
  ),
  ...challenge(
    "A correction spoken with a comma pause",
    [
      "In the pilot, \u201cclick filter, no wait, click export\u201d clicked Filter. The accessibility fast path resolved \u201cclick filter\u201d instantly, and the 200 ms safety window ended before the correction began. Measured, the synthesized voices pause 360\u2013440 ms at a comma.",
    ],
    ["The safety window became 550 ms: the longest comma pause plus about 60 ms for the voice detector to notice speech resuming. It costs nothing when the model is slower than 550 ms, which it almost always is."],
    "Every correction trial in the full run clicked the corrected target."
  ),
  ...challenge(
    "The graphics card disappeared mid-run",
    [
      "Partway through the night, DXGI capture failed with a null COM pointer. The laptop's NVIDIA GPU had crashed (\u201cGPU is lost\u201d until a reboot), and dxcam's import enumerates every adapter, so it failed before reaching the one still working.",
    ],
    ["On that failure, capture now tests each adapter and keeps only those that can create a device, then retries the import. The agent kept capturing on the integrated GPU."],
    "The final run completed on the integrated GPU. CPU-bound stages ran up to twice as slowly that night, and BENCHMARKS.md shows both runs."
  ),

  H1("What I would do next"),
  Bullet("A WebRTC edge/brain split: screen and microphone from a browser, actions back over a data channel, with the same four loops on a server."),
  Bullet("Run the speech models on the GPU, and stream the recogniser once a model fast enough for this CPU class exists."),
  Bullet("Learn the speculation policy: predict from the partial and the voice signal whether the user is about to stop, so fewer speculative calls are wasted."),
  Bullet("Multi-monitor support, and accessibility fast paths beyond a single \u201cclick X\u201d (menus, form fields)."),
];

const doc = document(body, { title: "Freefall: challenges and solutions", subtitle: "Freefall \u00B7 challenges and solutions" });
const out = path.join(__dirname, "..", "Freefall-Challenges-and-Solutions.docx");
d.Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  console.log("wrote", out, buf.length, "bytes");
});
