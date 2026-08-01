"""Text to PCM, for the simulated interlocutor.

Two implementations behind one interface, the same split as everywhere else in
this project: a deterministic mock that needs nothing but numpy, and Piper for
when the audio has to be real speech that Whisper can actually transcribe.

The mock is not trying to sound like a voice. It has to satisfy exactly three
properties, because those are the only ones the orchestrator can observe:

* **A findable onset and offset**, so the energy VAD has something real to
  detect and the endpointer has a genuine silence to wait through.
* **Duration proportional to text length**, at the rate Piper actually speaks
  (`SPEECH_MS_PER_CHAR`), so "interrupted 900 ms in" corresponds to a specific
  character offset in the reference string.
* **Syllable-rate amplitude modulation**, so a VAD with a hangover window is
  exercised the way real speech exercises it -- a flat tone would let a naive
  VAD look perfect by never producing an intra-word dip.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..calibration import SPEECH_MS_PER_CHAR, speech_ms
from .frame import SAMPLE_RATE


class Voice(ABC):
    """Renders a string to 16 kHz mono int16 PCM."""

    name: str = "abstract"

    @abstractmethod
    def render(self, text: str) -> np.ndarray: ...

    def duration_ms(self, text: str) -> float:
        return speech_ms(text)

    def char_at_ms(self, text: str, ms: float) -> int:
        """Which character of ``text`` is being spoken at ``ms`` into the audio.

        The inverse of the duration model, and the reason a barge-in placed at a
        wall-clock instant can be checked against a character offset.
        """
        if not text:
            return 0
        return max(0, min(len(text), int(round(ms / SPEECH_MS_PER_CHAR))))


class MockVoice(Voice):
    """Deterministic pseudo-speech. Same text always yields the same samples."""

    name = "mock"

    def __init__(self, f0: float = 130.0, amplitude: int = 9000, seed: int = 0):
        self.f0 = f0
        self.amplitude = amplitude
        self.seed = seed

    def render(self, text: str) -> np.ndarray:
        n = int(SAMPLE_RATE * self.duration_ms(text) / 1000.0)
        if n <= 0:
            return np.zeros(0, dtype=np.int16)

        t = np.arange(n) / SAMPLE_RATE
        # A couple of harmonics so the spectrum is not a single line, and a
        # syllable-rate envelope (~4.5 Hz) that dips between "syllables".
        carrier = (
            np.sin(2 * np.pi * self.f0 * t)
            + 0.5 * np.sin(2 * np.pi * 2 * self.f0 * t)
            + 0.25 * np.sin(2 * np.pi * 3 * self.f0 * t)
        )
        envelope = 0.55 + 0.45 * np.abs(np.sin(2 * np.pi * 4.5 * t))

        rng = np.random.default_rng(self.seed + (hash(text) & 0xFFFF))
        breath = 0.04 * rng.standard_normal(n)

        # 15 ms raised-cosine fades so onset and offset are steep enough for a
        # VAD to find, without the click of a hard edge.
        wave = (carrier / 1.75 + breath) * envelope
        ramp = min(int(0.015 * SAMPLE_RATE), n // 2)
        if ramp > 0:
            fade = 0.5 * (1 - np.cos(np.linspace(0, np.pi, ramp)))
            wave[:ramp] *= fade
            wave[-ramp:] *= fade[::-1]

        return (np.clip(wave, -1.0, 1.0) * self.amplitude).astype(np.int16)


class PiperVoice_(Voice):
    """Real speech, for Phase 4 onward. Requires the project venv."""

    name = "piper"

    def __init__(self, model_path: str):
        from piper import PiperVoice as _PV

        self._voice = _PV.load(model_path)
        self._cache: dict[str, np.ndarray] = {}

    def render(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text]
        chunks, rate = [], 22050
        for chunk in self._voice.synthesize(text):
            chunks.append(np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16))
            rate = chunk.sample_rate
        pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        out = _resample(pcm, rate, SAMPLE_RATE)
        self._cache[text] = out
        return out

    def duration_ms(self, text: str) -> float:
        return 1000.0 * len(self.render(text)) / SAMPLE_RATE


def _resample(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(pcm) == 0:
        return pcm.astype(np.int16)
    n_out = int(len(pcm) * dst / src)
    x = np.linspace(0, len(pcm) - 1, n_out)
    return np.interp(x, np.arange(len(pcm)), pcm.astype(np.float32)).astype(np.int16)


__all__ = ["Voice", "MockVoice", "PiperVoice_"]
