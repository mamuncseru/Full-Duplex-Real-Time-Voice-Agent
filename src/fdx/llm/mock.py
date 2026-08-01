"""Deterministic streaming LLM on the Phase 0f timing profile.

Replies come from the dialogue's canned table, emitted at the measured rate:
66 ms to the first piece, then one piece every 21.4 ms. Phase 0f also measured
what that rate means in context -- generation outruns speech by more than 10x --
so this mock reproduces the regime where the LLM is never the bottleneck and any
sink under-run is our own bug.

Cancellation is the behaviour actually being exercised. Each piece is recorded
into ``stats`` *before* the sleep that precedes the next one, so a task cancelled
mid-stream leaves behind an exact count of what was generated. That number minus
what the sink actually played is the wasted-work metric.
"""

from __future__ import annotations

from typing import AsyncIterator

from ..calibration import CHARS_PER_TOKEN, LLM_COLD_MS, LLM_INTER_TOKEN_MS, LLM_TTFT_MS
from ..clock import Clock
from ..dialogues import Dialogue
from .base import GenerationStats, Message, StreamingLLM


class MockLLM(StreamingLLM):
    name = "mock"
    is_mock = True

    def __init__(
        self,
        clock: Clock,
        dialogue: Dialogue,
        ttft_ms: float = LLM_TTFT_MS,
        inter_token_ms: float = LLM_INTER_TOKEN_MS,
    ):
        self.clock = clock
        self.dialogue = dialogue
        self.ttft_ms = ttft_ms
        self.inter_token_ms = inter_token_ms
        self._warm = False

    async def warmup(self) -> None:
        if not self._warm:
            await self.clock.sleep(LLM_COLD_MS / 1000.0)
            self._warm = True

    async def stream(
        self, messages: list[Message], stats: GenerationStats
    ) -> AsyncIterator[str]:
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        reply = self.dialogue.reply_to(user.strip())

        await self.clock.sleep(self.ttft_ms / 1000.0)
        for piece in _tokenise(reply):
            stats.record(piece)
            yield piece
            await self.clock.sleep(self.inter_token_ms / 1000.0)


def _tokenise(text: str) -> list[str]:
    """Split into ~3.8-character pieces on word boundaries.

    Word-aligned rather than fixed-width so that clause detection downstream
    sees punctuation attached to a word, the way a real tokeniser delivers it.
    """
    out: list[str] = []
    for word in text.split(" "):
        if not word:
            continue
        chunk = max(1, int(CHARS_PER_TOKEN))
        parts = [word[i : i + chunk] for i in range(0, len(word), chunk)] or [word]
        for i, part in enumerate(parts):
            out.append(part if (out == [] and i == 0) else (" " + part if i == 0 else part))
    return out


__all__ = ["MockLLM"]
