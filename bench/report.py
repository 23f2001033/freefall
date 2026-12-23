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
    if not pattern:
        return []
    rows = []
    for p in sorted(glob.glob(pattern)):
        rows += [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]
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
    for i, (m, p) in enumerate(zip(meds, p90s)):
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
        for k, (v, c) in enumerate(zip(segs, STAGE)):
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
    for i, (mode, label, color) in enumerate([("fixed", "Fixed 500 ms silence", ORANGE), ("smart_turn", "Smart Turn + parallel decode", BLUE)]):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=str(RES / "main-*.jsonl"))
    ap.add_argument("--ladder", default=str(RES / "ladder-*.jsonl"))
    ap.add_argument("--hearing", default=str(RES / "hearing.jsonl"))
    args = ap.parse_args()
    IMG.mkdir(parents=True, exist_ok=True)
    md = []
    main_rows = load(args.main)
    if main_rows:
        md += ["## Main results", main_table(main_rows), ""]
        chart_latency(main_rows, IMG / "latency.png")
        chart_breakdown(main_rows, IMG / "breakdown.png")
    lad = load(args.ladder)
    if lad:
        md += ["## Ablation ladder", ladder_table(lad), ""]
        chart_ladder(lad, IMG / "ladder.png")
    hear = load(args.hearing)
    if hear:
        chart_hearing(hear, IMG / "hearing.png")
        for mode in ("fixed", "smart_turn"):
            xs = [r["latency_ms"] for r in hear if r["mode"] == mode and r["latency_ms"] is not None]
            md.append(f"- hearing {mode}: p50 {med(xs):.0f} ms, p90 {pct(xs, 90):.0f} ms, n={len(xs)}")
    text = "\n".join(md)
    (RES / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
