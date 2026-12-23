"""Always-on-top status overlay that the agent itself cannot see.

The window is excluded from screen capture (WDA_EXCLUDEFROMCAPTURE). The user sees
the live transcript, what the agent is doing and how long it took, while DXGI
frames, and therefore the model, never contain the overlay.
"""

from __future__ import annotations

import ctypes
import queue
import threading

from .core.telemetry import now
from .core.win import exclude_from_capture

BG = "#111418"
FG = "#e8eaed"
DIM = "#8a9099"
ACCENT = {"idle": "#5f6368", "listening": "#34a853", "thinking": "#fbbc04", "acting": "#4285f4", "done": "#34a853", "error": "#ea4335"}


class Hud:
    def __init__(self, agent, width: int = 460, height: int = 178):
        self.agent = agent
        self.w, self.h = width, height
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="hud", daemon=True)
        self._stop = threading.Event()
        self.state = "idle"
        self.partial = ""
        self.committed = ""
        self.last_action = ""
        self.last_latency = ""
        self.note = ""
        agent.tel.subscribe(self._on_event)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _on_event(self, ev) -> None:
        self._q.put((ev["name"], ev.get("args", {}), ev["t"]))

    def _apply(self, name: str, a: dict, t: float) -> None:
        if name == "hear.start":
            self.state, self.partial = "listening", ""
        elif name in ("hear.partial", "intent.partial"):
            self.partial = a.get("text") or self.partial
        elif name == "intent.commit":
            self.committed, self.partial, self.state = a.get("text", ""), "", "thinking"
            self.note = f"turn p={a['p']:.2f}" if a.get("p") is not None else ""
        elif name == "spec.start":
            self.note = "speculating…"
        elif name == "spec.hit":
            self.note = f"speculation adopted (+{a['head_start_ms']:.0f} ms head start)"
        elif name == "fast_path.hit":
            self.note = "fast path (no model call)"
        elif name == "exec.dispatch":
            self.state = "acting"
            self.last_action = a.get("raw", "")
            if a.get("since_speech_end_ms") is not None and a.get("op") != "type":
                self.last_latency = f"{a['since_speech_end_ms']:.0f} ms"
        elif name == "guard.relocated":
            self.note = f"target moved {a['dx']:+d},{a['dy']:+d} px: followed it"
        elif name == "exec.stale":
            self.note = f"stale target: {a.get('reason')} → replanning"
        elif name == "task.done":
            self.state = "done"
        elif name in ("task.failed", "model.error"):
            self.state, self.note = "error", a.get("reason") or a.get("err", "")[:60]
        elif name == "barge_in":
            self.note = "you're speaking: holding actions"

    def _run(self) -> None:
        import tkinter as tk

        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.92)
        root.configure(bg=BG)
        sw = root.winfo_screenwidth()
        root.geometry(f"{self.w}x{self.h}+{sw - self.w - 16}+16")
        root.update_idletasks()
        try:
            hwnd = int(root.wm_frame(), 16)
        except Exception:
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        self.excluded = exclude_from_capture(hwnd)

        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", padx=12, pady=(10, 2))
        dot = tk.Canvas(top, width=12, height=12, bg=BG, highlightthickness=0)
        dot.pack(side="left")
        oval = dot.create_oval(1, 1, 11, 11, fill=ACCENT["idle"], outline="")
        title = tk.Label(top, text="Freefall", fg=FG, bg=BG, font=("Segoe UI Semibold", 11))
        title.pack(side="left", padx=(6, 0))
        lat = tk.Label(top, text="", fg="#8ab4f8", bg=BG, font=("Segoe UI Semibold", 11))
        lat.pack(side="right")
        heard = tk.Label(root, text="", fg=FG, bg=BG, font=("Segoe UI", 11), anchor="w", justify="left", wraplength=self.w - 24)
        heard.pack(fill="x", padx=12)
        action = tk.Label(root, text="", fg="#c8e6c9", bg=BG, font=("Consolas", 10), anchor="w")
        action.pack(fill="x", padx=12, pady=(4, 0))
        note = tk.Label(root, text="", fg=DIM, bg=BG, font=("Segoe UI", 9), anchor="w")
        note.pack(fill="x", padx=12)
        stats = tk.Label(root, text="", fg=DIM, bg=BG, font=("Segoe UI", 8), anchor="w")
        stats.pack(fill="x", padx=12, pady=(2, 8), side="bottom")

        def tick() -> None:
            if self._stop.is_set():
                root.destroy()
                return
            while True:
                try:
                    self._apply(*self._q.get_nowait())
                except queue.Empty:
                    break
            dot.itemconfigure(oval, fill=ACCENT.get(self.state, ACCENT["idle"]))
            if self.partial:
                heard.configure(text=f"“{self.partial}…”", fg=DIM)
            else:
                heard.configure(text=f"“{self.committed}”" if self.committed else "Speak an instruction…", fg=FG if self.committed else DIM)
            action.configure(text=f"▶ {self.last_action}" if self.last_action else "")
            lat.configure(text=f"last word → action {self.last_latency}" if self.last_latency else "")
            note.configure(text=self.note)
            obs = getattr(self.agent, "observer", None)
            th = getattr(self.agent, "thinker", None)
            parts = []
            if obs is not None:
                s = obs.stats()
                parts.append(f"frames {s['captured']} captured · {s['published']} changed · {th.stats['calls'] if th else 0} sent to model")
            if th is not None:
                parts.append(f"spec {th.stats['spec_hit']}/{th.stats['spec_started']} · fast {th.stats['fast_path']}")
            stats.configure(text="   ".join(parts))
            root.after(50, tick)

        root.after(50, tick)
        root.mainloop()


_ = now
