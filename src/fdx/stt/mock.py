"""Deterministic streaming STT with the Phase 0f latency profile.

Oracle-backed: it holds the dialogue and reveals the reference transcript in
proportion to how much speech audio it has consumed. That is the same
mock-backend pattern the sibling projects use -- the mock is allowed to know the
answer, because what is being tested is the orchestrator's control flow, not the
recogniser's accuracy.

It tracks which utterance it is on by counting silence-to-speech transitions in
the audio itself, rather than being told by the session. That keeps the oracle
out of the orchestrator: no code path in `session.py` ever holds the reference
text, so an accidental leak cannot flatter the result.

Two behaviours are modelled rather than idealised, because arms differ on them:

* **Latency grows with buffer length** (19 ms at 1 s, 23 ms at 2 s).
* **The tail is unstable.** Words are only marked stable once enough following
  audio has arrived, and the unstable tail is emitted truncated mid-word -- so
  an arm that starts generating from an unstable partial gets a genuinely
  different string than the one the final hypothesis settles on.
"""

from __future__ import annotations

from ..audio.frame import FRAME_MS, Frame
from ..calibration import SPEECH_MS_PER_CHAR, STT_COLD_MS, STT_FINAL_MS, stt_partial_ms
from ..clock import Clock
from ..dialogues import Dialogue
from .base import Hypothesis, StreamingSTT

STABILITY_LOOKAHEAD_MS = 200.0
"""Speech audio that must arrive *after* a word before it is called stable."""


class MockSTT(StreamingSTT):
    name = "mock"
    is_mock = True

    def __init__(
        self,
        clock: Clock,
        dialogue: Dialogue,
        partial_every_frames: int = 5,
        stability_lookahead_ms: float = STABILITY_LOOKAHEAD_MS,
    ):
        self.clock = clock
        self.dialogue = dialogue
        self.partial_every_frames = partial_every_frames
        self.stability_lookahead_ms = stability_lookahead_ms

        self._utterance = -1
        self._speech_ms = 0.0
        self._frames_since_partial = 0
        self._in_speech = False
        self._warm = False

    # -- lifecycle ------------------------------------------------------------

    async def warmup(self) -> None:
        if not self._warm:
            await self.clock.sleep(STT_COLD_MS / 1000.0)
            self._warm = True

    def reset(self) -> None:
        self._speech_ms = 0.0
        self._frames_since_partial = 0
        self._in_speech = False

    # -- audio path -----------------------------------------------------------

    def feed(self, frame: Frame) -> None:
        speech = not frame.is_silence
        if speech and not self._in_speech:
            # A new utterance begins. Counting transitions here is what keeps
            # the session from having to hand over the oracle index.
            self._utterance += 1
            self._speech_ms = 0.0
        self._in_speech = speech
        if speech:
            self._speech_ms += FRAME_MS
            self._frames_since_partial += 1

    @property
    def due_for_partial(self) -> bool:
        return self._frames_since_partial >= self.partial_every_frames

    # -- decoding -------------------------------------------------------------

    @property
    def _reference(self) -> str:
        turns = self.dialogue.turns
        if 0 <= self._utterance < len(turns):
            return turns[self._utterance].text
        return ""

    async def partial(self) -> Hypothesis | None:
        if self._speech_ms <= 0:
            return None
        self._frames_since_partial = 0
        await self.clock.sleep(stt_partial_ms(self._speech_ms / 1000.0) / 1000.0)
        return self._hypothesise(final=False)

    async def final(self) -> Hypothesis:
        await self.clock.sleep(STT_FINAL_MS / 1000.0)
        hyp = self._hypothesise(final=True)
        self.reset()
        return hyp

    def _hypothesise(self, final: bool) -> Hypothesis:
        ref = self._reference
        if final:
            return Hypothesis(
                text=ref, is_final=True, stable_chars=len(ref), audio_ms=self._speech_ms
            )

        revealed = min(len(ref), int(self._speech_ms / SPEECH_MS_PER_CHAR))
        text = ref[:revealed]

        stable_ms = max(0.0, self._speech_ms - self.stability_lookahead_ms)
        stable_upto = min(len(ref), int(stable_ms / SPEECH_MS_PER_CHAR))
        # Only whole words count as stable; a word boundary is the smallest unit
        # a downstream reader can safely act on.
        stable_chars = text.rfind(" ", 0, stable_upto + 1)
        stable_chars = 0 if stable_chars < 0 else stable_chars

        return Hypothesis(
            text=text,
            is_final=False,
            stable_chars=min(stable_chars, len(text)),
            audio_ms=self._speech_ms,
        )


__all__ = ["MockSTT"]
