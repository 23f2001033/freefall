# Recording the demo video

Target length: 2–3 minutes. The aim is to show that it works live, with your voice, and how the four hard questions are handled.

## Before recording

1. `freefall doctor` shows all checks ok (key, models, capture, microphone).
2. Close notifications: Focus assist on, or Do not disturb.
3. Start the recorder:
   - **Xbox Game Bar:** Win+Alt+R starts and stops. It records the focused app's window, so prefer OBS for the fullscreen arena.
   - **OBS:** Display Capture, 1080p, 30 fps, microphone audio on. Your voice should be on the recording.
4. Run one command once as a warm-up, so the first take isn't the cold start.

## Shot list

| # | Time | What to do | What to point out |
|---|---|---|---|
| 1 | 0:00 | Terminal: `freefall doctor` | Everything local except the model; warm model round trip |
| 2 | 0:15 | `python -m bench.demo`, then say the suggested **click** command | The HUD (bottom left) shows the transcript live, then "last word → action N ms" |
| 3 | 0:35 | Say the **correction**: "click archive, no wait, click export" | Only the second target is clicked |
| 4 | 0:50 | "search for wireless headphones" | Click, type and Enter streamed as separate lines, each executed as it arrives |
| 5 | 1:05 | "when the update banner appears, click dismiss" | The model is called once, then waits locally. The banner appears 3 s later and is dismissed with no polling |
| 6 | 1:25 | "click the blue … button while it is moving" (use the colour and label the header suggests) | There are two buttons with that label, so the model has to look. The layout jumps while it is generating, and the header says "guard followed it" |
| 7 | 1:45 | Ctrl+C. Run `freefall run --baseline` and say the same click command | The traditional loop on the same model and voice path. The terminal prints "N ms after last word" for each action |
| 8 | 2:05 | Show `docs/img/latency.png` and the BENCHMARKS.md summary table | Traditional vs Freefall, p50/p90, under-1 s rate |
| 9 | 2:25 | Optional: open `runs/trace-demo.json` in ui.perfetto.dev | The observe, listen, infer and execute tracks overlapping |

If a live take goes wrong, `python -m bench.demo --scripted` runs one trial of each benchmark scenario with the synthesized voice. It uses the benchmark's own layouts, audio and timing, and shows the measured latency in the header after each trial. It's useful for B-roll or a backup take. Say on the recording which mode you are using.

## Tips

- Speak normally and stop naturally. You don't need to wait in silence: the agent decides from your words and intonation.
- The HUD is visible to the recorder because the demo uses `--hud-recordable`. The agent's own frames mask it out.
- Shift+Esc stops a running task immediately.
