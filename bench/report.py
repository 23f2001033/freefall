"""Turn benchmark results into tables (markdown) and charts (docs/img/*.png).

    python -m bench.report --main bench/results/main-*.jsonl --ladder bench/results/ladder-*.jsonl

Palette: the validated default categorical slots. Freefall = slot 1 (blue),
Traditional = slot 2 (orange), stages = slots 3-5. Orange and slots 3-5 sit below
3:1 contrast on white, so every mark is direct-labeled.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
RES = ROOT / "bench" / "results"

BLUE, ORANGE = "#257de0", "#f47230"
STAGE = ["#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PRICE_IN, PRICE_OUT = 0.30 / 1e6, 2.50 / 1e6  # Gemini 3.5 Flash-Lite, $ per token (standard tier)


def load(pattern: str | None) -> list[dict]:
    """Rows from every file matching the pattern(s) (several separated by ;).

    A later file replaces earlier rows of the same scenario and agent, so a scenario that was
    re-run (e.g. after a fix) is reported from its newest run only."""
    if not pattern:
        return []
    rows: list[dict] = []
    for pat in pattern.split(";"):
        for p in sorted(glob.glob(pat.strip())):
            new = [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]
            keys = {(r.get("scenario"), r.get("agent")) for r in new}
            rows = [r for r in rows if (r.get("scenario"), r.get("agent")) not in keys] + new
    return rows


def pct(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else float("nan")


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def fmt(v, unit=" ms"):
    return "–" if v != v else f"{v:,.0f}{unit}"


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "Segoe UI", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": INK,
    })
    return plt


# tables
def main_table(rows: list[dict]) -> str:
    out = ["| Scenario | Agent | Success | Last word → first action p50 | p90 | Under 1 s | Task done p50 | Model calls / trial | Wrong clicks | $ / 1k tasks |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for sc in ["click", "moving", "correction", "type", "react"]:
        for ag in ["traditional", "freefall"]:
            rs = [r for r in rows if r["scenario"] == sc and r["agent"] == ag]
            if not rs:
                continue
            lat = [r["latency_ms"] for r in rs if r["success"] and r["latency_ms"] is not None]
            if sc == "react":
                lat = [r["reaction_ms"] for r in rs if r["success"] and r.get("reaction_ms") is not None]
            under = sum(1 for x in lat if x < 1000)
            cost = statistics.mean(r["input_tokens"] * PRICE_IN + r["output_tokens"] * PRICE_OUT for r in rs) * 1000
            name = "**Freefall**" if ag == "freefall" else "Traditional"
            out.append(
                f"| {sc} | {name} | {sum(r['success'] for r in rs)}/{len(rs)} | {fmt(med(lat))} | {fmt(pct(lat, 90))} | "
                f"{under}/{len(lat)} | {fmt(med([r['task_ms'] for r in rs if r['success']]))} | "
                f"{statistics.mean(r['calls'] for r in rs):.1f} | {sum(r['wrong_clicks'] + r['misses'] for r in rs)} | ${cost:.2f} |"
            )
    return "\n".join(out)


def ladder_table(rows: list[dict]) -> str:
    out = ["| Configuration (cumulative) | Last word → first action p50 | p90 | Δ p50 vs previous | Success | Calls / trial |",
           "|---|---|---|---|---|---|"]
    prev = None
    for ag in dict.fromkeys(r["agent"] for r in rows):
        rs = [r for r in rows if r["agent"] == ag]
        lat = [r["latency_ms"] for r in rs if r["success"] and r["latency_ms"] is not None]
        m = med(lat)
        delta = "–" if prev is None else f"{m - prev:+,.0f} ms"
        out.append(f"| {ag} | {fmt(m)} | {fmt(pct(lat, 90))} | {delta} | {sum(r['success'] for r in rs)}/{len(rs)} | {statistics.mean(r['calls'] for r in rs):.1f} |")
        prev = m
    return "\n".join(out)


# charts
def chart_latency(rows: list[dict], path: Path) -> None:
    plt = setup_mpl()
    scen = [s for s in ["click", "moving", "correction", "type", "react"] if any(r["scenario"] == s for r in rows)]
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.85 * len(scen)))
    rng = np.random.default_rng(0)
    yt, yl = [], []
    for i, sc in enumerate(scen):
        for j, (ag, color) in enumerate([("traditional", ORANGE), ("freefall", BLUE)]):
            key = "reaction_ms" if sc == "react" else "latency_ms"
            xs = [r[key] for r in rows if r["scenario"] == sc and r["agent"] == ag and r["success"] and r.get(key) is not None]
            y = i * 1.0 + (0.18 if j == 0 else -0.18)
            if xs:
                ax.scatter(xs, y + rng.uniform(-0.06, 0.06, len(xs)), s=34, color=color, edgecolor="white", linewidth=1.5, zorder=3)
                m = med(xs)
                ax.plot([m, m], [y - 0.13, y + 0.13], color=INK, linewidth=2, zorder=4)
                ax.text(max(xs) + 40, y, f"{'Traditional' if j == 0 else 'Freefall'}  p50 {m:,.0f} ms", va="center", fontsize=9.5, color=INK)
        yt.append(i)
        yl.append({"react": "react (screen change → click)", "moving": "moving target", "type": "type + submit"}.get(sc, sc))
    ax.axvline(1000, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1005, len(scen) - 0.45, "1 s target", color=MUTED, fontsize=9)
    ax.set_yticks(yt, yl)
    ax.invert_yaxis()
    ax.set_xlabel("last spoken word → first mouse/keyboard event (ms)   ·   each dot = one successful trial, bar = median")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    fig.savefig(path)
    plt.close(fig)


def chart_ladder(rows: list[dict], path: Path) -> None:
    plt = setup_mpl()
    labels = list(dict.fromkeys(r["agent"] for r in rows))
    meds = [med([r["latency_ms"] for r in rows if r["agent"] == a and r["success"]]) for a in labels]
    p90s = [pct([r["latency_ms"] for r in rows if r["agent"] == a and r["success"]], 90) for a in labels]
    fig, ax = plt.subplots(figsize=(9, 0.6 + 0.55 * len(labels)))
    y = np.arange(len(labels))
    colors = [ORANGE if a == "traditional" else BLUE for a in labels]
    ax.barh(y, meds, height=0.5, color=colors, edgecolor="white", linewidth=2, zorder=3)
    for i, (m, p) in enumerate(zip(meds, p90s, strict=True)):
        if p == p:
            ax.plot([m, p], [i, i], color=MUTED, linewidth=1.2, zorder=2)
        delta = "" if i == 0 else f"  ({m - meds[i - 1]:+,.0f})"
        ax.text(max(m, p if p == p else m) + 25, i, f"{m:,.0f} ms{delta}", va="center", fontsize=9.5, color=INK)
    ax.axvline(1000, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("median last word → first action (ms); thin line extends to p90   ·   same model, prompt, image, ASR")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def chart_breakdown(rows: list[dict], path: Path) -> None:
    """Where the time goes, median per stage (click scenario)."""
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(9, 2.3))
    names = ["end of turn", "model + prep", "execution"]
    for i, (ag, label) in enumerate([("traditional", "Traditional"), ("freefall", "Freefall")]):
        rs = [r for r in rows if r["agent"] == ag and r["scenario"] == "click" and r["success"] and r["latency_ms"] is not None]
        if not rs:
            continue
        commit = med([r["commit_ms"] for r in rs])
        total = med([r["latency_ms"] for r in rs])
        model = max(0.0, total - commit) if commit == commit else total
        segs = [commit, model, 0.0]
        left = 0.0
        for k, (v, c) in enumerate(zip(segs, STAGE, strict=True)):
            if v <= 0:
                continue
            ax.barh(i, v, left=left, height=0.5, color=c, edgecolor="white", linewidth=2)
            if v > 70:
                ax.text(left + v / 2, i, f"{names[k]}\n{v:,.0f} ms", ha="center", va="center", fontsize=8.5, color=INK)
            left += v
        ax.text(left + 20, i, f"{label}: {total:,.0f} ms", va="center", fontsize=9.5, color=INK)
    ax.set_yticks([0, 1], ["Traditional", "Freefall"])
    ax.invert_yaxis()
    ax.set_xlabel("median ms after the last spoken word (click scenario). In Freefall the model call starts during speech, so it overlaps the end-of-turn wait.")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def chart_hearing(rows: list[dict], path: Path) -> None:
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(9, 1.9))
    for i, (mode, color) in enumerate([("fixed", ORANGE), ("smart_turn", BLUE)]):
        xs = [r["latency_ms"] for r in rows if r["mode"] == mode and r["latency_ms"] is not None and r["commits"] == 1]
        if not xs:
            continue
        ax.scatter(xs, np.full(len(xs), i) + np.random.default_rng(i).uniform(-0.08, 0.08, len(xs)), s=30, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        m = med(xs)
        ax.plot([m, m], [i - 0.2, i + 0.2], color=INK, linewidth=2, zorder=4)
        ax.text(max(xs) + 15, i, f"p50 {m:,.0f} ms", va="center", fontsize=9.5)
    ax.set_yticks([0, 1], ["Fixed 500 ms silence", "Smart Turn + parallel decode"])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("last spoken word → committed transcript (ms)   ·   utterances committed in one piece")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def hearing_table(rows: list[dict]) -> str:
    out = ["| End-of-turn detection | Last word → commit p50 | p90 | Correct transcript, one commit | Premature commits |", "|---|---|---|---|---|"]
    for mode, name in [("fixed", "Fixed 500 ms silence (traditional)"), ("smart_turn", "Smart Turn v3.2 + text gate (Freefall)")]:
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        xs = [r["latency_ms"] for r in rs if r["latency_ms"] is not None]
        out.append(f"| {name} | {fmt(med(xs))} | {fmt(pct(xs, 90))} | {sum(r['correct'] for r in rs)}/{len(rs)} | {sum(r['premature'] for r in rs)} |")
    return "\n".join(out)


def asr_table(res: dict) -> str:
    out = ["| Recognizer | Type | Compute | Final text after speech end | Correct |", "|---|---|---|---|---|"]
    for name, r in res.items():
        comp = f"{r['chunk_compute_ms_p50']:.0f} ms / 160 ms chunk" if "chunk_compute_ms_p50" in r else f"{r['final_decode_ms_p50']:.0f} ms per decode"
        fin = f"{r['final_transcript_after_speech_end_ms_p50']:.0f} ms" if "final_transcript_after_speech_end_ms_p50" in r else "decoded at the pause (overlaps the turn check)"
        out.append(f"| {name} | {r['type']} | {comp} | {fin} | {r['correct']} |")
    return "\n".join(out)


MICRO_NAMES = {
    "capture_gdi_mss": ("Screenshot, GDI (what pyautogui/mss do)", "traditional"),
    "capture_dxgi_new_frame": ("Screenshot, DXGI desktop duplication (new frame)", "freefall"),
    "downscale_gray_1080p": ("Downscale 1080p to 1/4 gray", "freefall"),
    "tile_diff": ("Tile diff (16x16 tiles)", "freefall"),
    "png_encode_full_res": ("PNG encode, full resolution", "-"),
    "jpeg_encode_1280_q80": ("JPEG encode, 1280 px q80 (pre-encoded on settle in Freefall)", "both"),
    "guard_same": ("Guard: target unchanged", "freefall"),
    "guard_relocate": ("Guard: target moved 110 px, re-localized", "freefall"),
    "guard_stale": ("Guard: target vanished, stale", "freefall"),
    "vad_32ms_window": ("Silero VAD, one 32 ms window", "both"),
    "smart_turn_check": ("Smart Turn v3.2 check", "freefall"),
    "asr_final_decode_2s": ("Parakeet decode, 2 s utterance", "both"),
    "sendinput_move": ("SendInput dispatch", "both"),
}


def micro_table(res: dict) -> str:
    out = ["| Stage | p50 | p90 | Used by |", "|---|---|---|---|"]
    for k, (name, who) in MICRO_NAMES.items():
        if k in res:
            out.append(f"| {name} | {res[k]['p50_ms']:.2f} ms | {res[k]['p90_ms']:.2f} ms | {who} |")
    if "jpeg_bytes_kb" in res:
        out.append(f"| (JPEG size at 1280 px q80) | {res['jpeg_bytes_kb']['value']} KB | | |")
    return "\n".join(out)


def pipeline_table(rows: list[dict]) -> str:
    out = ["| Config (scripted model, first token after {ttft:.0f} ms) | Last word → commit p50 | Last word → first dispatch p50 | p90 | Speculation adopted | Model calls / command (cancelled) |",
           "|---|---|---|---|---|---|"]
    ttft = rows[0]["ttft_ms"] if rows else 0
    out[0] = out[0].format(ttft=ttft)
    for label in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == label]
        d = [r["dispatch_ms"] for r in rs if r["dispatch_ms"] is not None]
        c = [r["commit_ms"] for r in rs if r["commit_ms"] is not None and r["commit_ms"] > 0]
        out.append(f"| {label} | {fmt(med(c))} | {fmt(med(d))} | {fmt(pct(d, 90))} | {sum(r['spec_hit'] for r in rs)}/{len(rs)} | "
                   f"{statistics.mean(r['calls'] for r in rs):.2f} ({statistics.mean(r['cancelled'] for r in rs):.2f}) |")
    return "\n".join(out)


def idle_table(rows: list[dict]) -> str:
    out = ["| Agent | Duration | Model calls | Keepalive pings | Frames delivered by the OS | Frames published (changed) | Significant changes | CPU (% of one core) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['agent']} | {r['seconds']:.0f} s | {r['calls']} | {r['keepalives']} | {r['frames_captured']} | {r['frames_changed']} | {r['significant_changes']} | {r['cpu_pct_of_one_core']:.0f} |")
    return "\n".join(out)


def watch_table(rows: list[dict]) -> str:
    out = ["| Agent | Success | Model calls while waiting (p50) | Wait | Calls per minute of waiting | Reaction: banner → click p50 | Tokens / trial | $ / hour of waiting |",
           "|---|---|---|---|---|---|---|---|"]
    for ag in ["traditional", "freefall"]:
        rs = [r for r in rows if r["agent"] == ag and r["scenario"] == "watch"]
        if not rs:
            continue
        cw = [r["calls_waiting"] for r in rs if r.get("calls_waiting") is not None]
        ws = [r["wait_s"] for r in rs if r.get("wait_s")]
        per_min = med([c / w * 60 for c, w in zip(cw, ws, strict=False) if w])
        tok = statistics.mean(r["input_tokens"] + r["output_tokens"] for r in rs)
        per_call_cost = statistics.mean((r["input_tokens"] * PRICE_IN + r["output_tokens"] * PRICE_OUT) / max(1, r["calls"]) for r in rs)
        out.append(f"| {ag} | {sum(r['success'] for r in rs)}/{len(rs)} | {fmt(med(cw), '')} | {fmt(med(ws), ' s')} | {per_min:.1f} | "
                   f"{fmt(med([r['reaction_ms'] for r in rs if r.get('reaction_ms') is not None]))} | {tok:,.0f} | ${per_min * 60 * per_call_cost:.2f} |")
    return "\n".join(out)


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


NUMBERS = ROOT / "docs" / "challenges" / "numbers.json"
E2E = ("click", "moving", "correction", "type")  # scenarios timed from the last word (react is timed from the banner)


def headline(main_rows: list[dict], watch: list[dict], idle: list[dict], hear: list[dict], pipe: list[dict]) -> dict:
    """The numbers the challenges document quotes, computed from the same rows as the tables."""
    out: dict = {}
    for ag in ("traditional", "freefall"):
        lat = [r["latency_ms"] for r in main_rows
               if r["agent"] == ag and r["scenario"] in E2E and r["success"] and r["latency_ms"] is not None]
        if lat:
            out[f"e2e_{ag}_p50_ms"] = round(med(lat))
            out[f"e2e_{ag}_p90_ms"] = round(pct(lat, 90))
            out[f"e2e_{ag}_under_1s"] = f"{sum(x < 1000 for x in lat)} of {len(lat)}"
        e2e = [r for r in main_rows if r["agent"] == ag and r["scenario"] in E2E]
        if e2e:
            out[f"e2e_{ag}_success"] = f"{sum(bool(r['success']) for r in e2e)} of {len(e2e)}"
            req = [r["request_after_end_ms"] for r in e2e if r.get("request_after_end_ms") is not None]
            if req:
                out[f"e2e_{ag}_request_p50_ms"] = round(med(req))
        mv = [r for r in main_rows if r["agent"] == ag and r["scenario"] == "moving"]
        if mv:
            out[f"moving_wrong_clicks_{ag}"] = f"{sum(r['wrong_clicks'] + r['misses'] for r in mv)} in {len(mv)} trials"
        cw = [r["calls_waiting"] for r in watch if r["agent"] == ag and r.get("calls_waiting") is not None]
        if cw:
            out[f"watch_calls_{ag}"] = round(med(cw))
        rx = [r for r in main_rows if r["agent"] == ag and r["scenario"] == "react"]
        if rx:
            out[f"react_success_{ag}"] = f"{sum(bool(r['success']) for r in rx)} of {len(rx)}"
        ws = [r for r in watch if r["agent"] == ag]
        if ws:
            out[f"watch_success_{ag}"] = f"{sum(bool(r['success']) for r in ws)} of {len(ws)}"
    cpu = [r["cpu_pct_of_one_core"] for r in idle if r["agent"] == "freefall"]
    if cpu:
        out["idle_cpu_after_pct"] = round(med(cpu))
    for mode, key in (("fixed", "commit_fixed_p50_ms"), ("smart_turn", "commit_smart_p50_ms")):
        xs = [r["latency_ms"] for r in hear if r["mode"] == mode and r["latency_ms"] is not None]
        if xs:
            out[key] = round(med(xs))
    labels = list(dict.fromkeys(r["config"] for r in pipe))  # the newest run of each configuration wins
    for prefix, key in (("full", "full"), ("no speculation", "nospec")):
        lab = next((x for x in reversed(labels) if x.startswith(prefix)), None)
        if lab is None:
            continue
        rs = [r for r in pipe if r["config"] == lab]
        out[f"pipeline_dispatch_{key}_p50_ms"] = round(med([r["dispatch_ms"] for r in rs]))
        if key == "full":
            out["pipeline_commit_p50_ms"] = round(med([r["commit_ms"] for r in rs if r["commit_ms"] is not None and r["commit_ms"] > 0]))
            out["pipeline_calls_per_utt"] = round(statistics.mean(r["calls"] for r in rs), 2)
    return out


def update_numbers(new: dict) -> list[str]:
    nums = json.loads(NUMBERS.read_text(encoding="utf-8"))
    changed = [f"{k}: {nums.get(k)} -> {v}" for k, v in new.items() if nums.get(k) != v]
    nums.update(new)
    NUMBERS.write_text(json.dumps(nums, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=str(RES / "main-*.jsonl"))
    ap.add_argument("--ladder", default=str(RES / "ladder-*.jsonl"))
    ap.add_argument("--watch", default=str(RES / "watch-*.jsonl"))
    ap.add_argument("--idle", default=str(RES / "idle-*.jsonl"))
    ap.add_argument("--hearing", default=str(RES / "hearing.jsonl"))
    ap.add_argument("--pipeline", default=str(RES / "pipeline.jsonl"))
    args = ap.parse_args()
    IMG.mkdir(parents=True, exist_ok=True)
    md = []
    main_rows = load(args.main)
    if main_rows:
        md += ["## Main results", main_table(main_rows), ""]
        errs = sum(r.get("model_errors", 0) for r in main_rows)
        if errs:
            md += [f"> **Warning:** {errs} model calls failed in these runs (rate limit?). Check `model.error` in the traces.", ""]
        chart_latency(main_rows, IMG / "latency.png")
        chart_breakdown(main_rows, IMG / "breakdown.png")
    lad = load(args.ladder)
    if lad:
        md += ["## Ablation ladder", ladder_table(lad), ""]
        chart_ladder(lad, IMG / "ladder.png")
    watch = load(args.watch)
    if watch:
        md += ["## Waiting for a condition (watch)", watch_table(watch), ""]
    idle = load(args.idle)
    if idle:
        md += ["## Idle", idle_table(idle), ""]
    hear = load(args.hearing)
    if hear:
        chart_hearing(hear, IMG / "hearing.png")
        md += ["## End of turn", hearing_table(hear), ""]
    pipe = load(args.pipeline)
    if pipe:
        md += ["## Pipeline with a scripted model", pipeline_table(pipe), ""]
    asr = load_json(RES / "asr.json")
    if asr:
        md += ["## Speech recognizers", asr_table(asr), ""]
    micro = load_json(RES / "micro.json")
    if micro:
        md += ["## Per-stage costs", micro_table(micro), ""]
    text = "\n".join(md)
    (RES / "summary.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    changed = update_numbers(headline(main_rows, watch, idle, hear, pipe))
    if changed:
        print(f"\n{NUMBERS.relative_to(ROOT)} updated:\n  " + "\n  ".join(changed))
        print("Rebuild the challenges document: cd docs/challenges && node build.js")


if __name__ == "__main__":
    main()
