## Main results
| Scenario | Agent | Success | Last word → first action p50 | p90 | Under 1 s | Task done p50 | Model calls / trial | Wrong clicks | $ / 1k tasks |
|---|---|---|---|---|---|---|---|---|---|
| click | Traditional | 6/6 | 2,326 ms | 2,837 ms | 0/6 | 2,341 ms | 1.0 | 0 | $0.36 |
| click | **Freefall** | 6/6 | 1,141 ms | 3,734 ms | 3/6 | 1,147 ms | 2.5 | 0 | $0.24 |
| moving | Traditional | 0/6 | – | – | 0/0 | – | 1.0 | 5 | $0.36 |
| moving | **Freefall** | 6/6 | 1,411 ms | 3,369 ms | 0/6 | 1,415 ms | 3.3 | 0 | $0.46 |
| correction | Traditional | 6/6 | 2,520 ms | 2,880 ms | 0/6 | 2,535 ms | 1.0 | 0 | $0.36 |
| correction | **Freefall** | 6/6 | 1,662 ms | 4,890 ms | 0/6 | 1,665 ms | 3.2 | 0 | $0.47 |
| type | Traditional | 6/6 | 1,971 ms | 4,042 ms | 0/6 | 2,512 ms | 1.0 | 0 | $0.37 |
| type | **Freefall** | 6/6 | 2,944 ms | 5,122 ms | 0/6 | 2,953 ms | 2.2 | 0 | $0.47 |
| react | Traditional | 6/6 | 4,353 ms | 6,553 ms | 0/6 | 7,878 ms | 2.5 | 0 | $0.96 |
| react | **Freefall** | 6/6 | 2,697 ms | 4,793 ms | 0/6 | 5,722 ms | 2.7 | 0 | $1.18 |

## Ablation ladder
| Configuration (cumulative) | Last word → first action p50 | p90 | Δ p50 vs previous | Success | Calls / trial |
|---|---|---|---|---|---|
| traditional | 1,882 ms | 2,941 ms | – | 6/6 | 1.0 |
| +streaming | 1,688 ms | 4,512 ms | -194 ms | 6/6 | 1.0 |
| +live perception | 2,680 ms | 4,696 ms | +992 ms | 6/6 | 1.0 |
| +smart turn | 1,461 ms | 3,789 ms | -1,219 ms | 6/6 | 1.0 |
| +speculation | 1,265 ms | 2,137 ms | -195 ms | 6/6 | 3.0 |
| +accessibility (full) | 830 ms | 2,172 ms | -435 ms | 6/6 | 2.5 |

## Waiting for a condition (watch)
| Agent | Success | Model calls while waiting (p50) | Wait | Calls per minute of waiting | Reaction: banner → click p50 | Tokens / trial | $ / hour of waiting |
|---|---|---|---|---|---|---|---|
| traditional | 3/3 | 8 | 20 s | 24.0 | 5,154 ms | 10,048 | $0.56 |
| freefall | 3/3 | 1 | 20 s | 3.0 | 2,926 ms | 3,912 | $0.08 |

## Idle
| Agent | Duration | Model calls | Keepalive pings | Frames delivered by the OS | Frames published (changed) | Significant changes | CPU (% of one core) |
|---|---|---|---|---|---|---|---|
| traditional | 60 s | 0 | 0 | 0 | 0 | 0 | 4 |
| freefall | 60 s | 0 | 0 | 240 | 240 | 95 | 49 |

## End of turn
| End-of-turn detection | Last word → commit p50 | p90 | Correct transcript, one commit | Premature commits |
|---|---|---|---|---|
| Fixed 500 ms silence (traditional) | 639 ms | 692 ms | 33/36 | 3 |
| Smart Turn v3.2 + text gate (Freefall) | 264 ms | 372 ms | 33/36 | 3 |

## Pipeline with a scripted model
| Config (scripted model, first token after 450 ms) | Last word → commit p50 | Last word → first dispatch p50 | p90 | Speculation adopted | Model calls / command (cancelled) |
|---|---|---|---|---|---|
| full [before] | 208 ms | 608 ms | 720 ms | 13/16 | 3.31 (2.06) |
| no speculation [before] | 220 ms | 734 ms | 1,082 ms | 0/16 | 1.12 (0.00) |
| full [after] | 189 ms | 569 ms | 715 ms | 13/16 | 2.56 (1.44) |
| spec on settled only [after] | 191 ms | 716 ms | 778 ms | 3/16 | 1.12 (0.00) |
| no speculation [after] | 269 ms | 809 ms | 1,076 ms | 0/16 | 1.12 (0.00) |
| full [final 20261224-025032] | 292 ms | 644 ms | 802 ms | 14/16 | 2.69 (1.56) |
| no speculation [final 20261224-025032] | 274 ms | 800 ms | 978 ms | 0/16 | 1.12 (0.00) |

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
| Screenshot, GDI (what pyautogui/mss do) | 48.80 ms | 50.59 ms | traditional |
| Screenshot, DXGI desktop duplication (new frame) | 3.62 ms | 3.98 ms | freefall |
| Downscale 1080p to 1/4 gray | 1.96 ms | 2.60 ms | freefall |
| Tile diff (16x16 tiles) | 0.90 ms | 1.10 ms | freefall |
| PNG encode, full resolution | 32.89 ms | 38.69 ms | - |
| JPEG encode, 1280 px q80 (pre-encoded on settle in Freefall) | 5.93 ms | 6.37 ms | both |
| Guard: target unchanged | 2.31 ms | 2.52 ms | freefall |
| Guard: target moved 110 px, re-localized | 5.19 ms | 5.51 ms | freefall |
| Guard: target vanished, stale | 5.23 ms | 5.54 ms | freefall |
| Silero VAD, one 32 ms window | 0.27 ms | 0.32 ms | both |
| Smart Turn v3.2 check | 77.75 ms | 82.45 ms | freefall |
| Parakeet decode, 2 s utterance | 115.07 ms | 122.46 ms | both |
| SendInput dispatch | 0.44 ms | 0.49 ms | both |
| (JPEG size at 1280 px q80) | 95 KB | | |
