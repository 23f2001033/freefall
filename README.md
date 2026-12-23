# Freefall

**A voice-driven computer-use agent for Windows that starts working on your sentence before you finish it.** You speak, it looks at the screen and clicks, types or scrolls. Built for the Scogo AI internship challenge, *"Put OpenAI's SkyDive to Operation theater"*.

The traditional loop is *wait for silence → screenshot → call the model → wait for the full reply → act → repeat*. Freefall runs **four concurrent loops** instead (observe, listen, infer, execute) and keeps the model off the critical path wherever it can:

- it hears when you have finished a sentence from your intonation and words, not from a silence timer;
- it starts the model call on your words while you are still speaking;
- it executes each command the moment its line has streamed in;
- it checks every click against the live screen right before it fires, and follows a target that moved.

The model is the same (Gemini 3.5 Flash-Lite) in every comparison.

**Results** (real model, free-tier key, same audio for both agents; details in [BENCHMARKS.md](BENCHMARKS.md)):

| | Traditional loop | Freefall |
|---|---|---|
| Trials completed, all scenarios | 27/33 | **33/33** |
| Last word → first action, p50 | 2,230 ms | **1,609 ms** |
| Model request sent, relative to the last word | +708 ms | **−605 ms** |
| End of turn detected, same audio | 639 ms | **264 ms** |
| Clicks off target when the layout moves mid-reply | 5 in 6 | **0 in 6** |
| Model calls while waiting 20 s for a banner | 8 | **1** |
| First action with a 450 ms model (scripted) | – | **644 ms** |

The model's own time (1–7 s per reply on the free tier at peak) dominates the end-to-end numbers. The pipeline's share is what Freefall cuts.

| | |
|---|---|
| Demo video | *link added on submission* |
| How it works | [ARCHITECTURE.md](ARCHITECTURE.md): the four loops, and the answers to the four hard questions |
| Results | [BENCHMARKS.md](BENCHMARKS.md): traditional vs Freefall, ablation ladder, component costs |
| Build plan | [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md): research, component choices, milestones |

## Quick start

Requirements:
- Windows 10 2004+ or Windows 11;
- Python 3.12;
- a microphone;
- a [Gemini API key](https://aistudio.google.com/apikey);
- Microsoft Edge, for the benchmark arena only.

```powershell
git clone https://github.com/23f2001033/freefall
cd freefall

# 1. environment (uv: https://docs.astral.sh/uv/ ; plain venv + pip works too)
uv venv --python 3.12
uv pip install -e ".[dev]"
#   or:  py -3.12 -m venv .venv ;  .venv\Scripts\pip install -e ".[dev]"

# 2. local speech models into ./models (~110 MB: Silero VAD, Smart Turn v3.2, Parakeet TDT 110M)
.venv\Scripts\python scripts\download_models.py

# 3. API key
copy .env.example .env
notepad .env        # GEMINI_API_KEY=...

# 4. check everything: models, screen capture, microphone, accessibility, model latency
.venv\Scripts\freefall doctor

# 5. run it
.venv\Scripts\freefall run
```

Speak an instruction. A small overlay (bottom left) shows what it heard, what it did, and how long after your last word it acted. **Shift+Esc** stops the current task, and **Ctrl+C** in the terminal quits.

Things to try:
- "click the blue export button"
- "search for wireless headphones"
- "click archive, no wait, click export"
- "when the update banner appears, click dismiss"
- "scroll down"
- "open the second result"

### Options

| Command | What it does |
|---|---|
| `freefall run --text` | type instructions in the terminal instead of speaking |
| `freefall run --dry-run` | do everything except touch the mouse and keyboard |
| `freefall run --baseline` | run the traditional sequential loop instead, for comparison |
| `freefall run --hud-recordable` | keep the overlay visible to screen recorders (the agent's frames mask it instead) |
| `freefall run --hud-pos top-right` | move the overlay |
| `freefall run --model <id>` | another Gemini model |

`FREEFALL_*` environment variables override any field of [config.py](src/freefall/config.py): `FREEFALL_MIC_DEVICE`, `FREEFALL_HEDGE_MS`, `FREEFALL_ACT_GRACE_MS` and so on. Every run writes a timeline to `runs/trace-*.json`. Open it in [Perfetto](https://ui.perfetto.dev) to see the four loops overlap.

## Reproducing the benchmarks

> **The arena benchmarks take over the mouse and keyboard.** They open a fullscreen Edge window and click in it for several minutes. Don't touch the machine while they run.

Everything the documents quote, in one hands-off run of about 35 minutes. It checks the key with a real model round trip first, and finishes by rebuilding the tables, charts and the challenges document:

```powershell
.venv\Scripts\python -m bench.all
```

Or one at a time:

```powershell
.venv\Scripts\python -m bench.run                      # traditional vs Freefall, 5 scenarios x 6 trials
.venv\Scripts\python -m bench.run --ladder             # ablation ladder: one optimization at a time
.venv\Scripts\python -m bench.run --scenarios watch    # Q4: waiting 20 s for a banner on a busy screen
.venv\Scripts\python -m bench.run --idle 60            # Q4: 60 s of nobody speaking
.venv\Scripts\python -m bench.hearing_bench            # end-of-turn: fixed silence vs Smart Turn (headless)
.venv\Scripts\python -m bench.pipeline_bench           # pipeline overhead with a scripted model (headless)
.venv\Scripts\python -m bench.micro                    # per-stage costs
.venv\Scripts\python -m bench.report                   # tables + charts (docs/img) from bench/results
```

How the arena works:
- The arena ([bench/arena/index.html](bench/arena/index.html)) is a local page with seeded, randomized layouts. It reports ground truth over a WebSocket: which button was clicked, and what was searched.
- Utterances are synthesized once with the Windows speech engine. They are streamed in real time through each agent's own hearing pipeline via a virtual microphone, so every agent hears identical audio.
- Latency is measured from the **last spoken word** (the last voiced sample played) to the **first mouse or keyboard event** sent to the OS.

`bench.asr_bench` compares the speech recognizers that were evaluated. It needs `python scripts\download_models.py --asr-comparison`.

## Tests

```powershell
.venv\Scripts\python -m pytest          # unit + full-pipeline tests (synthetic screen, scripted model, dry run)
.venv\Scripts\python -m ruff check .
```

## Repository layout

```
src/freefall/        the agent (see ARCHITECTURE.md for the code map)
bench/               arena + harness, benchmarks, report generator, results
tests/               unit and pipeline tests
scripts/             model download
docs/                build plan, charts
```

## Notes and limitations

- Windows only (DXGI capture, UI Automation, SendInput), primary monitor.
- Speech recognition, voice activity, turn detection and screen understanding before the model call all run locally. Only the screenshot and the instruction go to Gemini, and only when a decision is needed.
- The benchmark voices are synthetic. Your own voice, microphone and room will differ, and `freefall doctor` plus a few spoken commands is the quickest check.
- The fake model in `freefall/think/fake.py` exists for tests and harness smoke runs. It is never used for reported numbers.
