## End of turn
| End-of-turn detection | Last word → commit p50 | p90 | Correct transcript, one commit | Premature commits |
|---|---|---|---|---|
| Fixed 500 ms silence (traditional) | 630 ms | 700 ms | 22/24 | 2 |
| Smart Turn v3.2 + text gate (Freefall) | 234 ms | 303 ms | 20/24 | 4 |

## Pipeline with a scripted model
| Config (scripted model, first token after 450 ms) | Last word → commit p50 | Last word → first dispatch p50 | p90 | Speculation adopted | Model calls / command (cancelled) |
|---|---|---|---|---|---|
| full [before] | 208 ms | 608 ms | 720 ms | 13/16 | 3.31 (2.06) |
| no speculation [before] | 220 ms | 734 ms | 1,082 ms | 0/16 | 1.12 (0.00) |
| full [after] | 189 ms | 569 ms | 715 ms | 13/16 | 2.56 (1.44) |
| spec on settled only [after] | 191 ms | 716 ms | 778 ms | 3/16 | 1.12 (0.00) |
| no speculation [after] | 269 ms | 809 ms | 1,076 ms | 0/16 | 1.12 (0.00) |

## Speech recognizers
| Recognizer | Type | Compute | Final text after speech end | Correct |
|---|---|---|---|---|
| Nemotron 3.5 streaming 0.6B (160 ms chunks) | streaming | 133 ms / 160 ms chunk | 353 ms | 6/6 |
| Kroko streaming zipformer | streaming | 58 ms / 160 ms chunk | 907 ms | 6/6 |
| Moonshine v2 base | offline (incremental re-decode) | 69 ms per decode | decoded at the pause (overlaps the turn check) | 6/6 |
| Parakeet TDT 110M (chosen) | offline (incremental re-decode) | 55 ms per decode | decoded at the pause (overlaps the turn check) | 6/6 |

## Per-stage costs
| Stage | p50 | p90 | Used by |
|---|---|---|---|
| Screenshot, GDI (what pyautogui/mss do) | 41.02 ms | 49.14 ms | traditional |
| Screenshot, DXGI desktop duplication (new frame) | 3.68 ms | 4.69 ms | freefall |
| Downscale 1080p to 1/4 gray | 1.76 ms | 2.38 ms | freefall |
| Tile diff (16x16 tiles) | 0.41 ms | 0.42 ms | freefall |
| PNG encode, full resolution | 15.17 ms | 22.49 ms | - |
| JPEG encode, 1280 px q80 (pre-encoded on settle in Freefall) | 6.15 ms | 7.65 ms | both |
| Guard: target unchanged | 0.10 ms | 0.11 ms | freefall |
| Guard: target moved 110 px, re-localized | 0.09 ms | 0.09 ms | freefall |
| Silero VAD, one 32 ms window | 0.14 ms | 0.37 ms | both |
| Smart Turn v3.2 check | 42.90 ms | 48.69 ms | freefall |
| Parakeet decode, 2 s utterance | 80.08 ms | 82.54 ms | both |
| SendInput dispatch | 0.15 ms | 0.23 ms | both |
| (JPEG size at 1280 px q80) | 70 KB | | |
