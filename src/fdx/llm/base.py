"""Streaming, cancellable reasoning.

The one requirement that shapes this interface is cancellation. In a half-duplex
system the LLM runs to completion and the interface can be a coroutine returning
a string. Here, generation is abandoned mid-sentence on most interesting turns,
so it has to be an async iterator consumed inside a task that can be cancelled —
and, critically, the *count of what was produced before the cancel* has to
survive, because "tokens generated but never spoken" is a reported metric.

Nothing here reports its own latency. The session stamps `LLM_FIRST_TOKEN` when
the first item comes out of the iterator, which correctly includes the time the
request spent queued behind whatever else was on the loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncIterator


@dataclass
class Message:
    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class GenerationStats:
    """Survives cancellation; the session reads it after the task dies."""

    tokens: int = 0
    text: str = ""
    cancelled: bool = False
    pieces: list[str] = field(default_factory=list)

    def record(self, piece: str) -> None:
        self.tokens += 1
        self.text += piece
        self.pieces.append(piece)


class StreamingLLM(ABC):
    name: str = "abstract"
    is_mock: bool = True

    @abstractmethod
    async def warmup(self) -> None:
        """Pay cold start up front. Phase 0f: 433 ms cold vs 66 ms warm."""

    @abstractmethod
    def stream(
        self, messages: list[Message], stats: GenerationStats
    ) -> AsyncIterator[str]:
        """Yield text pieces. Must record each into ``stats`` before yielding,
        so a cancellation between yields still leaves an accurate count."""


__all__ = ["StreamingLLM", "Message", "GenerationStats"]
