"""Deterministic streaming TTS on the Phase 0f timing profile.

122 ms to the first frame, then frames produced at 0.049x real time -- roughly
one millisecond of synthesis per 20 ms frame. The audio itself is the same
pseudo-speech the simulated user speaks, which keeps a session's recorded output
inspectable (and playable) without needing Piper.

The frames are tagged with character spans over the whole reply. That tagging is
the load-bearing part; the waveform is not.
"""

from __future__ import annotations

from typing import AsyncIterator

import numpy as np

from ..audio.frame import FRAME_MS, FRAME_SAMPLES, Frame
from ..audio.voice import MockVoice, Voice
from ..calibration import TTS_COLD_MS, TTS_FIRST_CHUNK_MS, TTS_REAL_TIME_FACTOR
from ..clock import Clock
from .base import StreamingTTS, SynthesisStats


class MockTTS(StreamingTTS):
    name = "mock"
    is_mock = True

    def __init__(
        self,
        clock: Clock,
        voice: Voice | None = None,
        first_chunk_ms: float = TTS_FIRST_CHUNK_MS,
        real_time_factor: float = TTS_REAL_TIME_FACTOR,
    ):
        self.clock = clock
        self.voice = voice or MockVoice(f0=165.0)
        self.first_chunk_ms = first_chunk_ms
        self.real_time_factor = real_time_factor
        self._warm = False

    async def warmup(self) -> None:
        if not self._warm:
            await self.clock.sleep(TTS_COLD_MS / 1000.0)
            self._warm = True

    async def synthesize(
        self, text: str, char_offset: int, stats: SynthesisStats
    ) -> AsyncIterator[Frame]:
        if not text:
            return
        stats.chunks.append(text)

        await self.clock.sleep(self.first_chunk_ms / 1000.0)

        pcm = self.voice.render(text)
        n = max(1, int(np.ceil(len(pcm) / FRAME_SAMPLES)))
        per_frame_s = (FRAME_MS * self.real_time_factor) / 1000.0

        for i in range(n):
            chunk = pcm[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            if len(chunk) < FRAME_SAMPLES:
                chunk = np.pad(chunk, (0, FRAME_SAMPLES - len(chunk)))
            frame = Frame(
                pcm=chunk,
                seq=i,
                source="tts",
                char_start=char_offset + round(i * len(text) / n),
                char_end=char_offset + round((i + 1) * len(text) / n),
                sample_index=i * FRAME_SAMPLES,
            )
            stats.frames += 1
            stats.chars = frame.char_end or stats.chars
            yield frame
            if per_frame_s > 0:
                await self.clock.sleep(per_frame_s)


__all__ = ["MockTTS"]
