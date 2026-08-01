"""Voice activity detection: the only thing standing between the agent and
either talking over the user or stopping every time they breathe.

The interface is deliberately synchronous and allocation-free. It runs on the
frame tick, ahead of everything else, because barge-in latency is measured from
the user's true speech onset and any delay here is charged directly to it. A VAD
that had to await would inherit the event loop's scheduling jitter into the
headline number.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..audio.frame import FRAME_MS, Frame


@dataclass(frozen=True)
class VadState:
    is_speech: bool
    """Post-hangover verdict: what the policy should act on."""

    raw_active: bool
    """Pre-hangover: this frame alone looked like speech."""

    speech_ms: float
    """Duration of the current speech run, 0 while silent."""

    silence_ms: float
    """Duration of the current silence run, 0 while speaking. The endpointer's
    input."""

    level_dbfs: float


class VAD(ABC):
    name: str = "abstract"

    @abstractmethod
    def push(self, frame: Frame) -> VadState: ...

    @abstractmethod
    def reset(self) -> None: ...


class _RunTracker:
    """Shared onset/hangover state machine.

    Both thresholds exist for the same reason and pull in opposite directions.
    ``onset_frames`` suppresses single-frame transients so a door slam does not
    stop the agent; raising it adds directly to barge-in latency.
    ``hangover_frames`` bridges the gaps *inside* speech -- stops and pauses
    between words -- so the endpointer does not fire mid-sentence; raising it
    adds directly to response latency. Phase 0f showed this trade is where 54%
    of the budget lives, so both are policy parameters, not constants.
    """

    def __init__(self, onset_frames: int = 2, hangover_frames: int = 12):
        self.onset_frames = onset_frames
        self.hangover_frames = hangover_frames
        self.reset()

    def reset(self) -> None:
        self._active = False
        self._above = 0
        self._below = 0
        self._speech_frames = 0
        self._silence_frames = 0

    def update(self, raw_active: bool) -> tuple[bool, float, float]:
        if raw_active:
            self._above += 1
            self._below = 0
        else:
            self._below += 1
            self._above = 0

        if not self._active and self._above >= self.onset_frames:
            self._active = True
            self._speech_frames = self._above
            self._silence_frames = 0
        elif self._active and self._below >= self.hangover_frames:
            self._active = False
            self._silence_frames = self._below
            self._speech_frames = 0
        elif self._active:
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1
            self._speech_frames = 0

        return (
            self._active,
            self._speech_frames * FRAME_MS,
            self._silence_frames * FRAME_MS,
        )


__all__ = ["VAD", "VadState", "_RunTracker"]
