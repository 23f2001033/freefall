"""A scripted stand-in model with configurable timing (tests and offline demos only).

Never used in reported benchmark numbers. Those always use the real Gemini model.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

from .prompt import Prompt


class FakeModel:
    def __init__(self, reply: str | Callable[[Prompt], str] = "done\n", ttft_s: float = 0.4, tokens_per_s: float = 200.0):
        self.reply = reply
        self.ttft_s = ttft_s
        self.tokens_per_s = tokens_per_s
        self.prompts: list[Prompt] = []
        self.usage = {"calls": 0, "cancelled": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}

    def _text(self, p: Prompt) -> str:
        return self.reply(p) if callable(self.reply) else self.reply

    async def stream(self, p: Prompt, prepaid: bool = False) -> AsyncIterator[str]:
        self.prompts.append(p)
        self.usage["calls"] += 1
        text = self._text(p)
        try:
            await asyncio.sleep(self.ttft_s)
            # ~4 chars per token
            for i in range(0, len(text), 4):
                yield text[i : i + 4]
                await asyncio.sleep(1 / self.tokens_per_s)
        except asyncio.CancelledError:
            self.usage["cancelled"] += 1
            raise

    async def complete(self, p: Prompt) -> str:
        self.prompts.append(p)
        self.usage["calls"] += 1
        text = self._text(p)
        await asyncio.sleep(self.ttft_s + len(text) / 4 / self.tokens_per_s)
        return text

    async def warmup(self) -> float:
        return 0.0

    async def keepalive(self, every_s: float) -> None:
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        pass
