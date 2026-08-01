"""Streaming synthesis, tagged with the text it renders.

The char-span tagging is the reason this interface is not just
``str -> bytes``. Contract #1 needs to answer "what had the user heard at the
moment of the flush", and the only place that question can be answered exactly
is at the frame that was playing. So every frame leaving synthesis carries the
character range of the *whole reply* that it renders, and ``char_offset`` is how
a clause synthesised on its own knows where it sits in that reply.

Synthesis runs far ahead of playback by design -- Phase 0f measured Piper at
0.049x real time -- so these iterators finish long before the audio they produce
has been heard. Everything downstream of here has to treat "synthesised" and
"heard" as different facts, which is exactly the distinction the naive-state
arm gets wrong.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncIterator

from ..audio.frame import Frame


@dataclass
class SynthesisStats:
    """Survives cancellation, like ``GenerationStats``."""

    frames: int = 0
    chars: int = 0
    cancelled: bool = False
    chunks: list[str] = field(default_factory=list)


class StreamingTTS(ABC):
    name: str = "abstract"
    is_mock: bool = True

    @abstractmethod
    async def warmup(self) -> None:
        """Phase 0f: 740 ms cold vs 122 ms warm -- the largest cold-start cost
        in the pipeline, and the one most likely to be blamed on the LLM."""

    @abstractmethod
    def synthesize(
        self, text: str, char_offset: int, stats: SynthesisStats
    ) -> AsyncIterator[Frame]:
        """Yield frames for ``text``, tagged with spans offset by
        ``char_offset`` so they index into the full reply."""


def split_clauses(text: str, mode: str) -> tuple[list[str], str]:
    """Split committed text from the pending remainder.

    ``mode`` is the ``tts_commit`` policy knob and is one of the direct
    latency/waste trades: committing at clause granularity starts audio sooner
    and throws away more when the user barges in.

    Returns ``(ready, remainder)``. ``remainder`` is text not yet safe to
    synthesise -- splitting mid-word would produce audible artefacts and would
    also break the char-span accounting.
    """
    if mode == "whole":
        return [], text

    enders = ".!?" if mode == "sentence" else ".!?,;:"
    ready: list[str] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in enders:
            # Require a following space (or end of string) so "3.5" and
            # abbreviations do not split.
            if i + 1 >= len(text) or text[i + 1] == " ":
                ready.append(text[start : i + 1])
                start = i + 1
    return ready, text[start:]


__all__ = ["StreamingTTS", "SynthesisStats", "split_clauses"]
