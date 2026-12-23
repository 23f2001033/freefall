import asyncio
import threading
import time

import cv2
import numpy as np

from freefall.act.commands import LineParser, parse_line
from freefall.act.guard import TargetGuard
from freefall.core.slot import LatestSlot
from freefall.hear.turn import _MEL, _WINDOW, HOP, N_FFT, N_SAMPLES, whisper_features
from freefall.perception.change import ChangeDetector, downscale_gray
from freefall.perception.frame import Frame


# slot (backpressure)
def test_slot_keeps_only_newest_and_counts_drops():
    s = LatestSlot()
    for i in range(30):  # 30 FPS producer
        s.publish(i)
    v, val = s.take()  # ~2 FPS consumer
    assert val == 29 and v == 30
    assert s.dropped == 29  # 29 frames were overwritten unread; nothing queued
    s.publish(30)
    assert s.take()[1] == 30 and s.dropped == 29


async def test_slot_wakes_async_consumer_from_thread():
    s = LatestSlot()
    threading.Timer(0.05, lambda: s.publish("frame")).start()
    t0 = time.perf_counter()
    v, val = await s.wait_newer(0, timeout=2)
    assert val == "frame" and time.perf_counter() - t0 < 1.0


# command language
def test_parse_commands():
    c = parse_line("click [412, 233] Save")
    assert c.op == "click" and (c.y, c.x) == (412, 233) and c.label == "Save"
    c = parse_line('dclick [10,20] "My File"')
    assert c.op == "dclick" and c.label == "My File"
    assert parse_line("click #12 Export").element == 12
    assert parse_line("type hello\\n").text == "hello\n"
    assert parse_line("key Ctrl+S").keys == "ctrl+s"
    s = parse_line("scroll down 5 [500, 500]")
    assert s.amount == -5 and s.x == 500
    assert parse_line("watch [0, 0, 100, 1000]").region == (0, 0, 100, 1000)
    assert parse_line("wait").op == "wait" and parse_line("done").op == "done"
    assert parse_line("Sure! I will click the button.") is None  # prose is ignored, never guessed
    assert parse_line("click [1200, -5] x").y == 1000  # clamped to the grid


def test_parse_box_click_uses_centre():
    c = parse_line("click [200, 100, 250, 180] Export")
    assert c is not None and c.op == "click" and (c.y, c.x) == (225, 140) and c.label == "Export"


def test_request_budget():
    from freefall.think.budget import RequestBudget

    b = RequestBudget(rpm=3)
    assert b.try_take(reserve=1) and b.try_take(reserve=1)
    assert not b.try_take(reserve=1)  # one left, kept for a required call
    assert asyncio.run(b.take()) < 0.01 and b.free() == 0


def test_streaming_parser_emits_each_line_as_soon_as_complete():
    p = LineParser()
    reply = "click [100, 200] File\ntype hello\nkey enter\ndone"
    got = []
    for i in range(0, len(reply), 3):  # arbitrary chunk boundaries, like a token stream
        got += [c.op for c in p.feed(reply[i : i + 3])]
        if i < 20:
            assert got in ([], ["click"])
    got += [c.op for c in p.flush()]
    assert got == ["click", "type", "key", "done"]


# change detection
def _screen(button_xy=(400, 300), w=1920, h=1080, label="Export"):
    img = np.full((h, w, 3), 235, np.uint8)
    for x in range(0, w, 240):  # some static texture
        cv2.putText(img, f"col {x}", (x + 10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1)
    x, y = button_xy
    cv2.rectangle(img, (x - 70, y - 22), (x + 70, y + 22), (200, 120, 40), -1)
    cv2.putText(img, label, (x - 45, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def _frame(img, seq=1):
    small = downscale_gray(img)
    return Frame(seq=seq, t=time.perf_counter(), bgr=img, small=small, dirty=np.zeros((1, 1), bool), change_ratio=0)


def test_change_detector_localizes_changes():
    d = ChangeDetector()
    a, b = _screen((400, 300)), _screen((400, 300))
    assert not d.compare(downscale_gray(a), downscale_gray(b)).any()
    c = _screen((400, 300))
    cv2.putText(c, "NEW BANNER", (1500, 900), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    grid = d.compare(downscale_gray(a), downscale_gray(c))
    rows, cols = np.nonzero(grid)
    assert grid.sum() >= 3
    assert cols.min() * 64 >= 1400 and rows.min() * 64 >= 800  # changes are where the banner is


# guard (Q2)
def test_guard_same_moved_gone_ambiguous():
    g = TargetGuard()
    planned = _frame(_screen((400, 300)), 1)
    # unchanged target region (something else changed): click as planned
    other = _screen((400, 300))
    cv2.putText(other, "clock 12:01", (1700, 1050), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    r = g.check(planned, _frame(other, 2), 400, 300)
    assert r.verdict == "same"
    # the button moved 120 px down (layout shift): follow it
    r = g.check(planned, _frame(_screen((400, 420)), 3), 400, 300)
    assert r.verdict == "relocated" and abs(r.x - 400) <= 2 and abs(r.y - 420) <= 2, r
    # the button is gone: stale
    gone = np.full_like(planned.bgr, 235)
    assert g.check(planned, _frame(gone, 4), 400, 300).verdict == "stale"
    # two identical buttons near the old spot: ambiguous -> stale (never guess)
    twin = _screen((400, 420))
    x, y = 400, 180
    cv2.rectangle(twin, (x - 70, y - 22), (x + 70, y + 22), (200, 120, 40), -1)
    cv2.putText(twin, "Export", (x - 45, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    assert g.check(planned, _frame(twin, 5), 400, 300).verdict == "stale"


def test_guard_colour_breaks_same_label_tie():
    # target and a same-label decoy in another colour, both pushed 110 px down:
    # grayscale matches both equally, colour picks the target
    g = TargetGuard()

    def scene(dy):
        img = _screen((400, 300 + dy))
        x, y = 400, 430 + dy
        cv2.rectangle(img, (x - 70, y - 22), (x + 70, y + 22), (40, 40, 210), -1)
        cv2.putText(img, "Export", (x - 45, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return img

    r = g.check(_frame(scene(0), 1), _frame(scene(110), 2), 400, 300)
    assert r.verdict == "relocated" and abs(r.x - 400) <= 2 and abs(r.y - 410) <= 2, r
    # and clicking the decoy follows the decoy
    r = g.check(_frame(scene(0), 1), _frame(scene(110), 2), 400, 430)
    assert r.verdict == "relocated" and abs(r.x - 400) <= 2 and abs(r.y - 540) <= 2, r


# Smart Turn features: optimized path == naive path
def _naive_features(audio):
    x = audio.astype(np.float64)
    x = x[-N_SAMPLES:] if len(x) > N_SAMPLES else np.pad(x, (N_SAMPLES - len(x), 0))
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    power = np.abs(np.fft.rfft(x[idx] * _WINDOW, n=N_FFT, axis=1)) ** 2
    log_spec = np.log10(np.maximum(_MEL @ power.T, 1e-10))[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def test_turn_features_match_naive():
    rng = np.random.default_rng(1)
    for n in (50, 1000, 32000, 127999, 128000, 150000):
        a = (rng.standard_normal(n) * 0.1).astype(np.float32)
        f = whisper_features(a)
        assert f.shape == (80, 800)
        assert np.abs(f - _naive_features(a)).max() < 1e-4


_ = asyncio


def test_dangling_text_gate():
    from freefall.hear.asr import dangling

    unfinished = ["Click the", "click the red button,", "When the update banner appears,", "When the update banner appears",
                  "If a popup shows up,", "open the", "type hello and"]
    finished = ["Click the red button.", "Click the red button, no wait, the green one.", "When the update banner appears, click dismiss.",
                "If a popup shows up, close it.", "Open settings.", "Scroll down.", "Search for invoices."]
    assert [t for t in unfinished if not dangling(t)] == []
    assert [t for t in finished if dangling(t)] == []


# watch: never miss a change that happened while the model was answering
def test_watch_baseline_is_the_frame_the_model_saw_and_early_done_rearms():
    from types import SimpleNamespace

    from freefall.config import Config
    from freefall.core.telemetry import Telemetry
    from freefall.task import Task
    from freefall.think.thinker import Thinker

    async def go():
        frames = LatestSlot()
        seen = _frame(np.zeros((200, 300, 3), np.uint8), seq=1)  # what the model looked at
        banner = np.zeros((200, 300, 3), np.uint8)
        banner[150:190, 180:290] = 255
        now_frame = _frame(banner, seq=2)  # the banner appeared while the model was answering
        frames.publish(now_frame)
        ex = SimpleNamespace()
        th = Thinker(Config(), None, frames, ex, SimpleNamespace(subscribe=lambda f: None), Telemetry())
        task = Task("when the banner appears, click dismiss")
        watch = parse_line("watch [0, 0, 1000, 1000]")
        watch.frame, watch.index_in_call = seen, 0
        th._on_watch(task, watch)
        assert th._watch.frame is seen  # so the next look at the screen sees the change at once

        # A watch-woken call that answers "done" without acting is asked again, at most twice.
        asked = []
        th._start_call = lambda t, mode, note="": asked.append((mode, note))
        th._watch_calls.add(7)
        done = parse_line("done")
        done.call_id, done.index_in_call, done.frame = 7, 0, seen
        assert th._veto_done(task, done) and asked[-1][0] == "watch" and "replied done" in asked[-1][1]
        assert th._veto_done(task, done) and not th._veto_done(task, done) and len(asked) == 2
        done.call_id = 8  # an ordinary call's done is respected
        assert not th._veto_done(Task("x"), done)

    asyncio.run(go())
