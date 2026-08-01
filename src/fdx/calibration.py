"""Latency constants measured in Phase 0f, not invented.

Every number here came off `nedc_012` (one A40) via `scripts/probe_floors.py`
and is preserved in `bench/floors.json`. The mock backends reproduce these
profiles exactly so that a session run with mocks has the same *shape* as one
run with the real models -- same critical path, same ordering, same places where
work gets thrown away -- while staying runnable with no GPU, no network and no
audio device.

The mocks are for developing and testing the orchestrator. They are never a
source of a reported latency number; `metrics` refuses to report from a session
whose backends were mock. What the mocks *do* legitimately produce are the
correctness numbers -- grounding-probe pass rate, state divergence, wasted
tokens -- because those depend on control flow, not on how fast a GPU is.
"""

from __future__ import annotations

# -- speech recognition (faster-whisper base.en, A40, float16) ----------------
STT_COLD_MS = 138.0
STT_PARTIAL_MS = 19.0
"""Decode of a ~1 s buffer. Grows slowly: 19 ms at 1 s, 23 ms at 2 s."""
STT_PARTIAL_GROWTH_MS_PER_S = 4.0
STT_FINAL_MS = 23.0

# -- reasoning (Qwen2.5-1.5B-Instruct, A40, fp16) -----------------------------
LLM_COLD_MS = 433.0
LLM_TTFT_MS = 66.0
LLM_INTER_TOKEN_MS = 21.4
LLM_INTER_TOKEN_P95_MS = 43.0

# -- synthesis (Piper en_US-lessac-medium, CPU) -------------------------------
TTS_COLD_MS = 740.0
TTS_FIRST_CHUNK_MS = 122.0
TTS_REAL_TIME_FACTOR = 0.049
"""Synthesis seconds per audio second. Well under 1, so TTS never starves the
sink -- see the Phase 0f note in ROADMAP.md."""

# -- speech rate --------------------------------------------------------------
SPEECH_MS_PER_CHAR = 51.0
"""Derived from Piper: 2.19 s of audio for a 43-character utterance. Used by the
mock voice to decide how long a string takes to say, which is what makes
"interrupted 900 ms in" correspond to a specific character offset."""

CHARS_PER_TOKEN = 3.8
"""Rough Qwen ratio, used to convert the mock LLM's token stream into text at a
realistic rate."""


def speech_ms(text: str) -> float:
    return len(text) * SPEECH_MS_PER_CHAR


def stt_partial_ms(buffer_seconds: float) -> float:
    return STT_PARTIAL_MS + STT_PARTIAL_GROWTH_MS_PER_S * max(0.0, buffer_seconds - 1.0)


__all__ = [n for n in dir() if n.isupper() or n.startswith(("speech_", "stt_"))]
