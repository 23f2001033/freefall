"""End-to-end pipeline tests: synthetic screen + scripted model, dry run (no OS input)."""

import asyncio
import threading

import cv2
import numpy as np

from freefall.agent import Agent
from freefall.config import Config
from freefall.core.telemetry import Telemetry, now
from freefall.hear.hearing import HearingEvent
from freefall.think.fake import FakeModel


class FakeScreen:
    """A 1920x1080 'desktop' whose button position can be changed from the test."""

    name = "fake"

    def __init__(self):
        self.button = (400, 300)
        self.version = 0
        self._served = -1
        self.lock = threading.Lock()

    def move(self, xy):
        with self.lock:
            self.button = xy
            self.version += 1

    def grab(self):
        with self.lock:
            if self._served == self.version:
                return None  # unchanged, like DXGI
            self._served = self.version
            x, y = self.button
        img = np.full((1080, 1920, 3), 235, np.uint8)
        for cx in range(0, 1920, 240):
            cv2.putText(img, f"col {cx}", (cx + 10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1)
        cv2.rectangle(img, (x - 70, y - 22), (x + 70, y + 22), (200, 120, 40), -1)
        cv2.putText(img, "Export", (x - 45, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return img

    def close(self):
        pass


def cfg(**kw):
    base = dict(dry_run=True, uia_index=False, fast_path=False, keepalive_s=0, hud=False, settle_ms=60, act_grace_ms=0)
    base.update(kw)
    return Config().with_(**base)


def dispatches(tel):
    return [e for e in tel.events() if e["name"] == "exec.dispatch"]


async def make(reply, ttft=0.3, **kw):
    tel = Telemetry()
    screen = FakeScreen()
    model = FakeModel(reply, ttft_s=ttft)
    agent = Agent(cfg(**kw), audio=False, model=model, tel=tel, screen_factory=lambda: screen)
    await agent.start()
    return agent, screen, model, tel


async def test_click_is_dispatched_from_streamed_line():
    # y=300/1080*1000≈278, x=400/1920*1000≈208
    agent, _, model, tel = await make("click [278, 208] Export\ndone\n")
    try:
        agent.say("click export")
        assert await agent.wait_idle(5) == "done"
        d = dispatches(tel)
        assert len(d) == 1 and abs(d[0]["args"]["x"] - 400) <= 3 and abs(d[0]["args"]["y"] - 300) <= 3
        assert model.usage["calls"] == 1
    finally:
        await agent.stop()


async def test_target_moves_during_generation_is_followed():
    agent, screen, model, tel = await make("click [278, 208] Export\ndone\n", ttft=0.4)
    try:
        agent.say("click export")
        await asyncio.sleep(0.15)  # model is "generating"
        screen.move((400, 430))  # layout shift while coordinates are being produced
        assert await agent.wait_idle(5) == "done"
        d = dispatches(tel)
        assert len(d) == 1 and abs(d[0]["args"]["y"] - 430) <= 3, d  # clicked where the button is NOW
        assert d[0]["args"]["verdict"] == "relocated"
    finally:
        await agent.stop()


async def test_target_vanishes_triggers_replan_not_misclick():
    calls = {"n": 0}

    def reply(prompt):
        calls["n"] += 1
        return "click [278, 208] Export\ndone\n" if calls["n"] == 1 else "say not visible\ndone\n"

    agent, screen, model, tel = await make(reply, ttft=0.4)
    try:
        agent.say("click export")
        await asyncio.sleep(0.15)
        screen.move((-500, -500))  # button disappears
        await agent.wait_idle(5)
        assert dispatches(tel) == []  # no stale click
        assert any(e["name"] == "exec.stale" for e in tel.events())
        assert model.usage["calls"] == 2  # replanned on a fresh frame
    finally:
        await agent.stop()


async def test_new_instruction_supersedes_and_cancels():
    agent, _, model, tel = await make("click [278, 208] Export\ndone\n", ttft=0.5)
    try:
        agent.say("click the red button")
        await asyncio.sleep(0.2)
        agent.say("no, click export")  # changed mind mid-generation
        assert await agent.wait_idle(5) == "done"
        assert model.usage["cancelled"] >= 1  # the first call was aborted mid-stream
        tasks = {e["args"]["task"] for e in dispatches(tel)}
        assert len(tasks) == 1  # only the second instruction acted
        assert "Previous instruction" in model.prompts[-1].text  # correction context reached the model
    finally:
        await agent.stop()


async def test_speculation_is_adopted_on_matching_commit_and_saves_time():
    agent, _, model, tel = await make("click [278, 208] Export\ndone\n", ttft=0.5, spec_stable_ms=50)
    try:
        h = agent.intents.handle
        h(HearingEvent("start", 1, now()))
        h(HearingEvent("partial", 1, now(), text="Click export"))
        await asyncio.sleep(0.45)  # user still finishing the sentence; speculative call in flight
        assert not dispatches(tel)  # nothing runs on a partial
        t_end = now()
        h(HearingEvent("commit", 1, now(), text="Click export.", t_last_voice=t_end, final=True))
        assert await agent.wait_idle(5) == "done"
        d = dispatches(tel)
        assert len(d) == 1 and model.usage["calls"] == 1  # the speculative call was reused
        assert d[0]["args"]["since_speech_end_ms"] < 300  # most of the model latency was hidden
        assert any(e["name"] == "spec.hit" for e in tel.events())
    finally:
        await agent.stop()


async def test_speculation_discarded_when_words_change():
    def reply(prompt):
        return "click [278, 208] Export\ndone\n" if "export" in prompt.text.lower() else "say no\ndone\n"

    agent, _, model, tel = await make(reply, ttft=0.3, spec_stable_ms=50)
    try:
        h = agent.intents.handle
        h(HearingEvent("start", 1, now()))
        h(HearingEvent("partial", 1, now(), text="Click delete"))
        await asyncio.sleep(0.2)
        h(HearingEvent("commit", 1, now(), text="Click delete, no wait, export.", t_last_voice=now(), final=True))
        assert await agent.wait_idle(5) == "done"
        assert any(e["name"] == "spec.miss" for e in tel.events())
        d = dispatches(tel)
        assert len(d) == 1 and d[0]["args"]["label"] == "Export"
    finally:
        await agent.stop()


async def test_idle_costs_nothing():
    agent, screen, model, tel = await make("done\n")
    try:
        for i in range(10):  # the screen keeps changing, nobody speaks
            screen.move((400 + i * 30, 300))
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.3)
        assert model.usage["calls"] == 0
        assert agent.observer.stats()["published"] >= 5
    finally:
        await agent.stop()
