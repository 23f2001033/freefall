"""Gemini client tuned for latency.

* One long-lived HTTP/2 connection (httpx), opened and warmed at startup and kept
  warm while idle, so no call pays TCP + TLS setup.
* Streaming: text deltas are yielded as they arrive. Cancelling the consumer
  closes the stream, so output tokens stop being generated (and billed).
* Minimal thinking, a capped output budget, and configurable media resolution.
* Optional hedging (tail-latency control, Dean & Barroso, "The Tail at Scale"): if
  no first token arrives within `hedge_ms`, fire a duplicate request and keep
  whichever streams first.
* A client-side request budget (think/budget.py) keeps every caller inside the
  per-minute quota, and transient 503 "high demand" / 429 errors are retried
  before the first token (nothing has been acted on yet, so a retry is safe).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx
from google import genai
from google.genai import errors, types

from ..core.telemetry import Telemetry, now
from .budget import budget_for
from .prompt import SYSTEM_PROMPT, Prompt

_SENTINEL = object()

_MEDIA = {
    "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
    "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
}
_THINK = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}


class GeminiModel:
    def __init__(
        self,
        api_key: str,
        model: str,
        tel: Telemetry,
        thinking_level: str = "minimal",
        media_resolution: str = "medium",
        max_output_tokens: int = 256,
        hedge_ms: int = 0,
        system_prompt: str = SYSTEM_PROMPT,
        rpm_limit: int = 0,
    ):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in .env)")
        self.model = model
        self.tel = tel
        self.hedge_ms = hedge_ms
        self.budget = budget_for(model, rpm_limit)
        self._http = httpx.AsyncClient(
            http2=True,
            timeout=httpx.Timeout(60.0, connect=10.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=600),
        )
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(httpx_async_client=self._http))
        cfg = dict(system_instruction=system_prompt, max_output_tokens=max_output_tokens)
        if thinking_level in _THINK:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=_THINK[thinking_level])
        if media_resolution in _MEDIA:
            cfg["media_resolution"] = _MEDIA[media_resolution]
        self.config = types.GenerateContentConfig(**cfg)
        self.last_call_t = 0.0
        self.usage = {
            "calls": 0,
            "cancelled": 0,
            "errors": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "hedges_fired": 0,
            "hedges_won": 0,
            "retries": 0,
            "quota_wait_s": 0.0,
        }

    def _contents(self, p: Prompt) -> list[types.Content]:
        return [
            types.Content(
                role="user",
                parts=[types.Part.from_bytes(data=p.image, mime_type=p.image_mime), types.Part.from_text(text=p.text)],
            )
        ]

    def _record_usage(self, um) -> None:
        if um is None:
            return
        self.usage["input_tokens"] += um.prompt_token_count or 0
        self.usage["output_tokens"] += (um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
        self.usage["cached_tokens"] += um.cached_content_token_count or 0

    @staticmethod
    def _chunk_text(chunk) -> str:
        try:
            parts = chunk.candidates[0].content.parts or []
        except (AttributeError, IndexError, TypeError):
            return ""
        return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))

    def optional_slot(self, reserve: int) -> bool:
        """Claim a request slot for an optional call (speculation) only if more than `reserve` are free."""
        return self.budget.try_take(reserve)

    async def _slot(self) -> None:
        waited = await self.budget.take()
        if waited > 0.005:
            self.usage["quota_wait_s"] += waited
            self.tel.instant("model.quota_wait", "infer", ms=waited * 1000)

    @staticmethod
    def _transient(e: Exception) -> bool:
        return isinstance(e, errors.APIError) and getattr(e, "code", None) in (429, 500, 503)

    async def _open_stream(self, p: Prompt, prepaid: bool):
        """Start a stream and wait for its first chunk, retrying transient errors. Returns (iterator, first chunk)."""
        for attempt in range(3):
            if attempt or not prepaid:
                await self._slot()
            self.usage["calls"] += 1
            self.last_call_t = now()
            try:
                it = await self.client.aio.models.generate_content_stream(model=self.model, contents=self._contents(p), config=self.config)
                try:
                    first = await it.__anext__()
                except StopAsyncIteration:
                    first = None
                return it, first
            except Exception as e:
                if attempt == 2 or not self._transient(e):
                    raise
                self.usage["retries"] += 1
                self.tel.instant("model.retry", "infer", code=getattr(e, "code", None), attempt=attempt + 1)
                await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError("unreachable")

    async def _stream_once(self, p: Prompt, prepaid: bool = False) -> AsyncIterator[str]:
        it, first = await self._open_stream(p, prepaid)
        last_um = None

        async def chunks():
            if first is not None:
                yield first
            async for c in it:
                yield c

        try:
            async for chunk in chunks():
                if chunk.usage_metadata is not None:
                    last_um = chunk.usage_metadata
                text = self._chunk_text(chunk)
                if text:
                    yield text
        except asyncio.CancelledError:
            self.usage["cancelled"] += 1
            raise
        finally:
            self._record_usage(last_um)
            aclose = getattr(it, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass

    async def stream(self, p: Prompt, prepaid: bool = False) -> AsyncIterator[str]:
        """prepaid: the caller already claimed a request slot (optional_slot)."""
        if self.hedge_ms <= 0:
            async for t in self._stream_once(p, prepaid):
                yield t
            return
        async for t in self._hedged(p, prepaid):
            yield t

    async def _pump(self, p: Prompt, q: asyncio.Queue, prepaid: bool = False) -> None:
        try:
            async for t in self._stream_once(p, prepaid):
                await q.put(t)
            await q.put(_SENTINEL)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await q.put(e)

    async def _hedged(self, p: Prompt, prepaid: bool = False) -> AsyncIterator[str]:
        qa: asyncio.Queue = asyncio.Queue()
        ta = asyncio.create_task(self._pump(p, qa, prepaid))
        tasks = [ta]
        try:
            ga = asyncio.create_task(qa.get())
            done, _ = await asyncio.wait({ga}, timeout=self.hedge_ms / 1000)
            if done or not self.budget.try_take(0):  # a hedge is optional: only with a free slot
                winner_q, first = qa, await ga
            else:
                self.usage["hedges_fired"] += 1
                self.tel.instant("model.hedge", "infer")
                qb: asyncio.Queue = asyncio.Queue()
                tb = asyncio.create_task(self._pump(p, qb, prepaid=True))
                tasks.append(tb)
                gb = asyncio.create_task(qb.get())
                done, pending = await asyncio.wait({ga, gb}, return_when=asyncio.FIRST_COMPLETED)
                for g in pending:
                    g.cancel()
                if gb in done and ga not in done:
                    self.usage["hedges_won"] += 1
                    winner_q, first = qb, gb.result()
                    ta.cancel()
                else:
                    winner_q, first = qa, ga.result()
                    tb.cancel()
            item = first
            while True:
                if item is _SENTINEL:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
                item = await winner_q.get()
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    async def complete(self, p: Prompt) -> str:
        """Non-streaming call (what a traditional loop does). Same budget and retries as streaming."""
        for attempt in range(3):
            await self._slot()
            self.usage["calls"] += 1
            self.last_call_t = now()
            try:
                resp = await self.client.aio.models.generate_content(model=self.model, contents=self._contents(p), config=self.config)
                break
            except Exception as e:
                if attempt == 2 or not self._transient(e):
                    raise
                self.usage["retries"] += 1
                self.tel.instant("model.retry", "infer", code=getattr(e, "code", None), attempt=attempt + 1)
                await asyncio.sleep(0.5 * (attempt + 1))
        self._record_usage(resp.usage_metadata)
        return self._chunk_text(resp)

    async def warmup(self) -> float:
        """Open and warm the connection with a tiny text-only request. Returns seconds."""
        await self._slot()
        t0 = now()
        cfg = types.GenerateContentConfig(max_output_tokens=1, thinking_config=self.config.thinking_config)
        try:
            await self.client.aio.models.generate_content(model=self.model, contents="ok", config=cfg)
        except Exception as e:
            self.tel.instant("model.warmup_error", "infer", err=repr(e))
            raise
        dt = now() - t0
        self.last_call_t = now()
        self.tel.instant("model.warmup", "infer", ms=dt * 1000)
        return dt

    async def ping(self) -> float:
        """Model metadata lookup on the same connection: keeps it warm, costs no generate quota or tokens."""
        t0 = now()
        await self.client.aio.models.get(model=self.model)
        dt = now() - t0
        self.last_call_t = now()
        self.tel.instant("model.ping", "infer", ms=dt * 1000)
        return dt

    async def keepalive(self, every_s: float) -> None:
        """Keep the connection warm while idle, with pings that cost nothing."""
        while True:
            await asyncio.sleep(every_s / 3)
            if now() - self.last_call_t >= every_s:
                try:
                    await self.ping()
                except Exception:
                    pass

    async def aclose(self) -> None:
        await self._http.aclose()
