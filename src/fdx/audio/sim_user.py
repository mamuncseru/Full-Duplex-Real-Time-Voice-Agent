"""The scripted interlocutor, and the only holder of ground truth.

Contract #4 lives here. Because this component *decides* when the user starts
talking, it can log that instant exactly, and every detection latency in the
results is measured against a known number rather than an estimate. No
microphone setup can produce this measurement.

Two structural details matter:

* **The microphone never stops.** Even between turns this publishes silence
  frames at frame rate, exactly as a real capture device does. An endpointer
  that only sees audio while someone is talking has nothing to endpoint *on*.
* **Cue resolution is event-driven, not scheduled.** "Interrupt 900 ms after the
  agent's first audio" is resolved by waiting on the session's signal and then
  sleeping, so the barge-in lands 900 ms into the agent's actual speech however
  long the agent took to start. Pre-computing the wall-clock instant would make
  a slow arm get interrupted at a different point in its sentence than a fast
  one, and the arms would no longer be comparable.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..clock import Clock, Deadlines
from ..dialogues import Anchor, Dialogue, Kind, Turn
from ..events import Ev, EventLog
from .bus import AudioBus
from .frame import FRAME_SAMPLES, FRAME_SECONDS, Frame
from .voice import MockVoice, Voice

SPEECH = "user"
SILENCE = "silence"


@dataclass
class Signals:
    """What the interlocutor waits on. Set by the session, never by policy."""

    agent_first_audio: asyncio.Event = field(default_factory=asyncio.Event)
    agent_reply_end: asyncio.Event = field(default_factory=asyncio.Event)

    def reset(self) -> None:
        self.agent_first_audio.clear()
        self.agent_reply_end.clear()


@dataclass
class SpokenTurn:
    """What the script actually did, for the graders and the timeline."""

    index: int
    turn: Turn
    onset_t: float
    offset_t: float
    frames: int


class SimUser:
    """Plays a dialogue onto the uplink bus at wall-clock pace."""

    def __init__(
        self,
        clock: Clock,
        bus: AudioBus,
        log: EventLog,
        dialogue: Dialogue,
        signals: Signals,
        voice: Voice | None = None,
    ):
        self.clock = clock
        self.bus = bus
        self.log = log
        self.dialogue = dialogue
        self.signals = signals
        self.voice = voice or MockVoice()

        self._pending: deque[Frame] = deque()
        self._seq = 0
        self._prev_source = SILENCE
        self._script_done = asyncio.Event()
        self._current: int = -1
        self.spoken: list[SpokenTurn] = []
        self._onset_t: float | None = None
        self._frames_this_turn = 0

    # -- the real-time side ---------------------------------------------------

    async def run(self) -> None:
        """Publish one frame per period, forever, until cancelled.

        It does not stop when the script runs out. A real capture device keeps
        delivering silence, and the endpointer needs that silence to decide the
        last turn is over -- an earlier version ended the stream with the script
        and the final utterance was never answered, because the threshold could
        not elapse. The session owns termination; this owns the microphone.
        """
        driver = asyncio.create_task(self._drive(), name="simuser:script")
        sched = Deadlines(self.clock, FRAME_SECONDS)
        try:
            while True:
                await sched.tick()
                self._emit(self._pending.popleft() if self._pending else self._silence())
        finally:
            driver.cancel()
            try:
                await driver
            except asyncio.CancelledError:
                pass

    def _silence(self) -> Frame:
        f = Frame.silence(self._seq, source=SILENCE)
        self._seq += 1
        return f

    def _emit(self, frame: Frame) -> None:
        # Ground-truth onset/offset are read off the transition between silence
        # and speech frames, so they are stamped at the instant the frame is put
        # on the bus rather than when it was queued.
        if frame.source == SPEECH and self._prev_source != SPEECH:
            self._onset_t = self.clock.now()
            self._frames_this_turn = 0
            turn = self.dialogue.turns[self._current]
            self.log.emit(
                Ev.USER_SPEECH_ONSET,
                source="sim_user",
                turn_index=self._current,
                kind=turn.kind.value,
                text=turn.text,
                barge_in=turn.is_barge_in,
            )
        elif frame.source != SPEECH and self._prev_source == SPEECH:
            self._close_turn()

        if frame.source == SPEECH:
            self._frames_this_turn += 1

        self._prev_source = frame.source
        self.bus.publish(frame)

    def _close_turn(self) -> None:
        turn = self.dialogue.turns[self._current]
        now = self.clock.now()
        self.log.emit(
            Ev.USER_SPEECH_OFFSET,
            source="sim_user",
            turn_index=self._current,
            kind=turn.kind.value,
            text=turn.text,
        )
        self.spoken.append(
            SpokenTurn(
                index=self._current,
                turn=turn,
                onset_t=self._onset_t if self._onset_t is not None else now,
                offset_t=now,
                frames=self._frames_this_turn,
            )
        )

    # -- the script side ------------------------------------------------------

    async def _drive(self) -> None:
        for i, turn in enumerate(self.dialogue.turns):
            await self._await_cue(turn)
            self._current = i
            self._queue(turn)
            # Wait for the queue to drain before considering the next cue, so
            # "after reply end" is measured from a turn that has actually been
            # spoken.
            while self._pending:
                await self.clock.sleep(FRAME_SECONDS)
            self.log.emit(
                Ev.USER_UTTERANCE_DONE, source="sim_user", turn_index=i, text=turn.text
            )
        self._script_done.set()

    async def _await_cue(self, turn: Turn) -> None:
        cue = turn.cue
        if cue.anchor is Anchor.AGENT_AUDIO:
            await self.signals.agent_first_audio.wait()
        elif cue.anchor is Anchor.REPLY_END:
            await self.signals.agent_reply_end.wait()
        await self.clock.sleep(cue.delay_ms / 1000.0)

    def _queue(self, turn: Turn) -> None:
        for _ in range(_n_frames(turn.lead_silence_ms)):
            self._pending.append(self._silence())

        pcm = self.voice.render(turn.text)
        n = max(1, int(np.ceil(len(pcm) / FRAME_SAMPLES)))
        for i in range(n):
            chunk = pcm[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            if len(chunk) < FRAME_SAMPLES:
                chunk = np.pad(chunk, (0, FRAME_SAMPLES - len(chunk)))
            # Char span lets a grader ask "how much of the utterance had been
            # spoken when the agent reacted", the mirror of the sink's spans.
            self._pending.append(
                Frame(
                    pcm=chunk,
                    seq=self._seq,
                    source=SPEECH,
                    char_start=round(i * len(turn.text) / n),
                    char_end=round((i + 1) * len(turn.text) / n),
                    sample_index=i * FRAME_SAMPLES,
                )
            )
            self._seq += 1

        for _ in range(_n_frames(turn.trail_silence_ms)):
            self._pending.append(self._silence())

    # -- introspection --------------------------------------------------------

    @property
    def done(self) -> bool:
        return self._script_done.is_set() and not self._pending

    def ground_truth(self, index: int) -> SpokenTurn | None:
        for s in self.spoken:
            if s.index == index:
                return s
        return None

    def barge_in_turns(self) -> list[Turn]:
        return [t for t in self.dialogue.turns if t.is_barge_in and t.kind is Kind.SPEECH]


def _n_frames(ms: float) -> int:
    return max(0, int(round(ms / 1000.0 / FRAME_SECONDS)))


__all__ = ["SimUser", "Signals", "SpokenTurn", "SPEECH", "SILENCE"]
