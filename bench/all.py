"""Every benchmark the documents quote, in one hands-off run (about 35 minutes).

    python -m bench.all              # everything
    python -m bench.all --skip micro,hearing   # leave steps out (names below)

Steps, in order:
  doctor    the checks in `freefall doctor`, including a real model round trip; stops here on failure
  micro     per-stage costs (opens a 40 px window in the top-left corner)
  hearing   end of turn: fixed silence vs Smart Turn on the same synthesized audio (headless)
  pipeline  scripted model, speculation on vs off (headless)
  main      traditional vs Freefall on the five arena scenarios, real model
  ladder    ablation ladder on the click scenario, real model
  watch     waiting 20 s for a banner on a busy screen, real model
  idle      60 s of nobody speaking, screen animating
  report    tables, charts, summary.md and the challenges document's numbers
  document  rebuilds docs/Freefall-Challenges-and-Solutions.docx (needs node)

From "main" on, the arena runs full screen and the agents move the real mouse and
type. Hands off the machine until it prints "all done". The full log goes to
bench/results/all-<time>.log.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
PY = sys.executable


def steps(stamp: str) -> list[tuple[str, list[str], Path]]:
    run = [PY, "-m", "bench.run"]
    return [
        ("doctor", [PY, "-m", "freefall.cli", "doctor"], ROOT),
        ("micro", [PY, "-m", "bench.micro"], ROOT),
        ("hearing", [PY, "-m", "bench.hearing_bench"], ROOT),
        ("pipeline", [PY, "-m", "bench.pipeline_bench", "--only", "full;no speculation", "--tag", f"final {stamp}"], ROOT),
        ("main", run, ROOT),
        ("ladder", [*run, "--ladder"], ROOT),
        ("watch", [*run, "--scenarios", "watch", "--repeats", "3", "--tag", "watch"], ROOT),
        ("idle", [*run, "--idle", "60"], ROOT),
        ("report", [PY, "-m", "bench.report"], ROOT),  # arguments filled in from the runs above
        ("document", ["node", "build.js"], ROOT / "docs" / "challenges"),
    ]


def run_step(cmd: list[str], cwd: Path, log) -> tuple[int, str]:
    """Run one step, echoing its output to the console and the log. Returns (exit code, output)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                         text=True, encoding="utf-8", errors="replace")
    out = []
    assert p.stdout is not None
    for line in p.stdout:
        out.append(line)
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    return p.wait(), "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip", default="", help="comma-separated step names to leave out")
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    RES.mkdir(exist_ok=True)
    log_path = RES / f"all-{stamp}.log"
    files: dict[str, str] = {}  # bench.run kind -> results file it wrote
    t_all = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        for name, cmd, cwd in steps(stamp):
            if name in skip:
                continue
            if name in ("ladder", "watch"):
                # the quota is per minute and each step is a new process: let the previous step's requests age out
                print("(waiting 62 s for the request quota window to clear)")
                time.sleep(62)
            if name == "report":
                for kind in ("main", "ladder", "watch", "idle"):
                    if kind in files:
                        cmd = [*cmd, f"--{kind}", files[kind]]
            banner = f"\n=== {name}: {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))}\n"
            sys.stdout.write(banner)
            log.write(banner)
            t0 = time.monotonic()
            code, out = run_step(cmd, cwd, log)
            took = f"=== {name}: exit {code} after {time.monotonic() - t0:.0f} s\n"
            sys.stdout.write(took)
            log.write(took)
            m = re.search(r"^results: (.+\.jsonl)\s*$", out, re.M)
            if m:
                files[name] = m.group(1).strip()
            if code != 0:
                if name == "doctor":
                    print("doctor failed: fix the checks above (API key in .env?) and run again.")
                    return 1
                print(f"step {name} failed; carrying on with the rest (see {log_path.name}).")
    print(f"\nall done in {(time.monotonic() - t_all) / 60:.0f} min. Results: {', '.join(files.values()) or '-'}; log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
