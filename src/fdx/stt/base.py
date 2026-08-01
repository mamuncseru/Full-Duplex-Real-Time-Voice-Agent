"""Streaming speech recognition.

The interface separates *buffering* from *decoding* because they have wildly
different costs and only one of them is on the critical path. ``feed`` is called
on the frame tick and must be free. ``partial`` and ``final`` are awaited by a
worker task and cost real milliseconds (Phase 0f: 19 ms and 23 ms), so they run
off the audio path.

``Hypothesis.stable_chars`` is the field the aggressive arms depend on. A
streaming recogniser's tail is volatile -- the last word or two routinely change
when more audio arrives -- so an arm that starts the LLM early has to know which
prefix it can trust. Answering from an unstable tail is a real failure mode, and
``metrics`` reports it as "ASR instability harm" rather than letting it hide
inside the success rate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..audio.frame import Frame


@dataclass(frozen=True)
class Hypothesis:
    text: str
    is_final: bool
    stable_chars: int
    """Length of the prefix unlikely to change with more audio."""

    audio_ms: float
    """Speech audio consumed to produce this. Not wall-clock time."""

    @property
    def stable_text(self) -> str:
        return self.text[: self.stable_chars]

    @property
    def is_stable(self) -> bool:
        return self.stable_chars >= len(self.text)


class StreamingSTT(ABC):
    name: str = "abstract"
    is_mock: bool = True

    @abstractmethod
    async def warmup(self) -> None:
        """Pay the cold-start cost before the session accepts audio.

        Phase 0f measured 138 ms cold against 23 ms warm. Skipping this does not
        make the system faster, it moves the cost onto the user's first turn.
        """

    @abstractmethod
    def feed(self, frame: Frame) -> None:
        """Buffer one frame. Called on the audio tick; must not block."""

    @property
    @abstractmethod
    def due_for_partial(self) -> bool:
        """Whether enough new audio has arrived to be worth decoding again.

        Phase 0f showed partials cost 19-23 ms, so this can be aggressive; the
        limit is contention with the final decode, not the cost itself."""

    @abstractmethod
    async def partial(self) -> Hypothesis | None:
        """Decode the buffer so far. ``None`` if there is nothing to say yet."""

    @abstractmethod
    async def final(self) -> Hypothesis:
        """Decode and close the utterance."""

    @abstractmethod
    def reset(self) -> None:
        """Drop the buffer and start a new utterance."""


__all__ = ["StreamingSTT", "Hypothesis"]
