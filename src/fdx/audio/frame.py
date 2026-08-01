"""The 20 ms frame — the quantum of every measurement in this system.

Latency here is always counted in frames that crossed a boundary, never in
"time the function returned", so the frame carries enough provenance to answer
the two questions the contracts need:

* **Which text produced this audio?** ``char_start``/``char_end`` are offsets
  into the reply string being spoken. When the sink is flushed mid-sentence, the
  ``char_end`` of the last frame that actually reached the user *is* the spoken
  prefix (contract #1). Carrying the span on the frame is what makes that a
  lookup instead of an estimate.

* **Where in the source utterance did this come from?** ``sample_index`` lets a
  detection be compared against the script's ground-truth onset sample, which is
  how barge-in latency becomes exact (contract #4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320
FRAME_SECONDS = FRAME_MS / 1000.0
DTYPE = np.int16

_SILENCE = np.zeros(FRAME_SAMPLES, dtype=DTYPE)
_SILENCE.flags.writeable = False


@dataclass(frozen=True, slots=True)
class Frame:
    """One 20 ms mono 16 kHz int16 PCM frame.

    ``pcm`` is not copied on construction and must not be mutated by the
    producer afterwards; frames are shared by every subscriber on the bus.
    """

    pcm: np.ndarray
    seq: int
    source: str = ""
    char_start: int | None = None
    char_end: int | None = None
    sample_index: int | None = None

    def __post_init__(self) -> None:
        if self.pcm.shape != (FRAME_SAMPLES,) or self.pcm.dtype != DTYPE:
            raise ValueError(
                f"frame must be ({FRAME_SAMPLES},) {DTYPE.__name__}, "
                f"got {self.pcm.shape} {self.pcm.dtype}"
            )

    @property
    def rms(self) -> float:
        """Root-mean-square amplitude in [0, 1]. The energy VAD's only input."""
        x = self.pcm.astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(x * x)))

    @property
    def dbfs(self) -> float:
        r = self.rms
        return -100.0 if r <= 1e-9 else float(20.0 * np.log10(r))

    @property
    def is_silence(self) -> bool:
        return not self.pcm.any()

    @classmethod
    def silence(cls, seq: int, source: str = "", **kw) -> "Frame":
        return cls(pcm=_SILENCE, seq=seq, source=source, **kw)


def pcm_to_frames(
    pcm: np.ndarray,
    source: str = "",
    start_seq: int = 0,
    char_spans: list[tuple[int, int]] | None = None,
) -> Iterator[Frame]:
    """Slice a PCM buffer into frames, zero-padding the tail.

    ``char_spans`` (one ``(start, end)`` per emitted frame, if known) attaches
    the text provenance the spoken-prefix contract needs.
    """
    if pcm.dtype != DTYPE:
        raise ValueError(f"expected {DTYPE.__name__} pcm, got {pcm.dtype}")
    n = len(pcm)
    for i, off in enumerate(range(0, max(n, 1), FRAME_SAMPLES)):
        chunk = pcm[off : off + FRAME_SAMPLES]
        if len(chunk) < FRAME_SAMPLES:
            chunk = np.pad(chunk, (0, FRAME_SAMPLES - len(chunk)))
        span = char_spans[i] if char_spans and i < len(char_spans) else (None, None)
        yield Frame(
            pcm=chunk,
            seq=start_seq + i,
            source=source,
            char_start=span[0],
            char_end=span[1],
            sample_index=off,
        )


def frames_to_pcm(frames: list[Frame]) -> np.ndarray:
    if not frames:
        return np.zeros(0, dtype=DTYPE)
    return np.concatenate([f.pcm for f in frames])


def ms(n_frames: int) -> float:
    """Milliseconds of audio in ``n_frames``."""
    return n_frames * FRAME_MS


__all__ = [
    "SAMPLE_RATE",
    "FRAME_MS",
    "FRAME_SAMPLES",
    "FRAME_SECONDS",
    "Frame",
    "pcm_to_frames",
    "frames_to_pcm",
    "ms",
]
