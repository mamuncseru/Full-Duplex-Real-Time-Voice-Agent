"""Energy VAD — the dependency-free floor.

Crude on purpose. It is the baseline every smarter detector has to beat, and it
is what runs in the test suite where Silero cannot. Its known failure is exactly
the one that matters here: it cannot tell "no, I meant Tuesday" from "mhm",
because both are speech-shaped energy. Discriminating those is the backchannel
classifier's job in Phase 5, and keeping the VAD dumb keeps that boundary clean.
"""

from __future__ import annotations

from ..audio.frame import Frame
from .base import VAD, VadState, _RunTracker


class EnergyVAD(VAD):
    name = "energy"

    def __init__(
        self,
        threshold_dbfs: float = -45.0,
        onset_frames: int = 2,
        hangover_frames: int = 12,
    ):
        self.threshold_dbfs = threshold_dbfs
        self._runs = _RunTracker(onset_frames, hangover_frames)

    def push(self, frame: Frame) -> VadState:
        level = frame.dbfs
        raw = level > self.threshold_dbfs
        active, speech_ms, silence_ms = self._runs.update(raw)
        return VadState(
            is_speech=active,
            raw_active=raw,
            speech_ms=speech_ms,
            silence_ms=silence_ms,
            level_dbfs=level,
        )

    def reset(self) -> None:
        self._runs.reset()


__all__ = ["EnergyVAD"]
