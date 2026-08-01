"""The downlink: the only stage whose output the user actually hears.

Everything upstream -- LLM tokens, TTS frames -- is provisional. The sink is
where speech becomes irreversible, so it is the authority for two things the
rest of the system has to ask it about rather than assume:

1. **What was heard.** ``flush()`` returns the character offset of the last
   audio the user will actually receive. That number, not the generated string,
   is what gets written to conversation state (contract #1).

2. **What was wasted.** Frames discarded from the pending queue are TTS work
   that was synthesised and thrown away -- the compute price of speaking early.

The hardware buffer is modelled explicitly. A real DAC has frames already
committed that cannot be recalled, so a barge-in cannot stop audio instantly and
the user *does* hear those frames. Both facts matter: the first inflates stop
latency, the second extends the spoken prefix. A sink that pretended flush was
instantaneous would report a stop latency no real device can achieve and would
truncate the transcript before what the user heard.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

from ..clock import Clock, Deadlines
from ..events import Ev, EventLog
from .frame import FRAME_MS, FRAME_SECONDS, Frame


@dataclass(frozen=True)
class FlushPoint:
    """The result of interrupting playback. The spoken-prefix contract's datum."""

    t: float
    spoken_char_end: int | None
    """Chars of the reply the user will have heard once the hardware buffer
    drains. ``None`` if no tagged frame ever played."""

    frames_played: int
    frames_committed: int
    """Already in the hardware buffer at flush time: uncancellable, still heard."""

    frames_dropped: int
    """Discarded from the pending queue: synthesised, never heard, wasted."""

    @property
    def audio_ms_heard(self) -> float:
        return (self.frames_played + self.frames_committed) * FRAME_MS

    @property
    def audio_ms_wasted(self) -> float:
        return self.frames_dropped * FRAME_MS

    def as_dict(self) -> dict:
        return {
            "t": round(self.t, 6),
            "spoken_char_end": self.spoken_char_end,
            "frames_played": self.frames_played,
            "frames_committed": self.frames_committed,
            "frames_dropped": self.frames_dropped,
            "audio_ms_heard": self.audio_ms_heard,
            "audio_ms_wasted": self.audio_ms_wasted,
        }


@dataclass
class SinkStats:
    frames_played: int = 0
    frames_dropped: int = 0
    underruns: int = 0
    late_ticks: int = 0
    max_lateness: float = 0.0
    lateness: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        s = sorted(self.lateness)
        p95 = s[int(0.95 * (len(s) - 1))] if s else 0.0
        return {
            "frames_played": self.frames_played,
            "frames_dropped": self.frames_dropped,
            "audio_ms_played": self.frames_played * FRAME_MS,
            "audio_ms_wasted": self.frames_dropped * FRAME_MS,
            "underruns": self.underruns,
            "late_ticks": self.late_ticks,
            "p95_lateness_ms": round(p95 * 1000, 3),
            "max_lateness_ms": round(self.max_lateness * 1000, 3),
        }


class PlaybackSink:
    """Consumes frames at wall-clock pace and records what was heard.

    Producers (TTS) may run ahead of real time; that is the point of streaming.
    The sink is the thing that refuses to.
    """

    def __init__(
        self,
        clock: Clock,
        log: EventLog,
        hw_buffer_frames: int = 0,
        name: str = "sink",
    ):
        if hw_buffer_frames < 0:
            raise ValueError("hw_buffer_frames must be >= 0")
        self.clock = clock
        self.log = log
        self.hw_buffer_frames = hw_buffer_frames
        self.name = name

        self._pending: deque[Frame] = deque()
        self._hw: deque[Frame] = deque()
        self._open = False
        self._started = False
        self._last_played: Frame | None = None
        self._drained = asyncio.Event()
        self._drained.set()
        self.first_frame = asyncio.Event()
        """Set when audio first becomes audible for the current stream. The
        interlocutor's "interrupt 900 ms into the reply" cue anchors on this,
        so it must fire at playback, not at synthesis."""
        self._task: asyncio.Task | None = None

        self.stats = SinkStats()
        self.played: list[Frame] = []

    # -- producer side ---------------------------------------------------------

    def open_stream(self) -> None:
        """Declare that frames are coming. Starvation is an under-run from now on."""
        self._open = True
        self._started = False
        self._last_played = None
        self._drained.clear()
        self.first_frame.clear()

    def enqueue(self, frame: Frame) -> None:
        if not self._open:
            raise RuntimeError("enqueue() on a closed sink stream; call open_stream()")
        self._pending.append(frame)

    def end_stream(self) -> None:
        """No more frames. Remaining audio drains normally, then LAST_FRAME."""
        self._open = False

    # -- interruption ----------------------------------------------------------

    def flush(self) -> FlushPoint:
        """Stop as soon as physically possible; report what will have been heard.

        Synchronous and immediate, because barge-in handling cannot afford to
        await. The hardware buffer is *not* discarded -- those frames are already
        gone -- so the reported ``spoken_char_end`` looks ahead to include them.
        """
        dropped = list(self._pending)
        self._pending.clear()
        self._open = False

        committed = list(self._hw)
        tail = committed[-1] if committed else self._last_played
        spoken_char_end = tail.char_end if tail is not None else None

        self.stats.frames_dropped += len(dropped)
        point = FlushPoint(
            t=self.clock.now(),
            spoken_char_end=spoken_char_end,
            frames_played=self.stats.frames_played,
            frames_committed=len(committed),
            frames_dropped=len(dropped),
        )
        self.log.emit(Ev.SINK_FLUSHED, source=self.name, **point.as_dict())
        return point

    async def wait_drained(self) -> None:
        await self._drained.wait()

    @property
    def is_speaking(self) -> bool:
        return bool(self._pending or self._hw)

    @property
    def spoken_char_end(self) -> int | None:
        tail = self._hw[-1] if self._hw else self._last_played
        return tail.char_end if tail is not None else None

    # -- real-time side --------------------------------------------------------

    async def run(self) -> None:
        """Tick forever at frame rate. Cancelled at session end."""
        sched = Deadlines(self.clock, FRAME_SECONDS)
        while True:
            late, skipped = await sched.tick()
            self._record_tick(late, skipped)
            self._tick()

    def start(self) -> asyncio.Task:
        self._task = asyncio.create_task(self.run(), name=f"sink:{self.name}")
        return self._task

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def _record_tick(self, late: float, skipped: int) -> None:
        self.stats.lateness.append(late)
        self.stats.max_lateness = max(self.stats.max_lateness, late)
        if late > FRAME_SECONDS / 2:
            self.stats.late_ticks += 1
        if skipped and self.is_speaking:
            self.stats.underruns += skipped
            self.log.emit(
                Ev.SINK_UNDERRUN,
                source=self.name,
                reason="tick_skipped",
                skipped=skipped,
                lateness_ms=round(late * 1000, 3),
            )

    def _tick(self) -> None:
        if self._pending:
            self._hw.append(self._pending.popleft())
        elif self._open and self._started:
            # Mid-utterance with nothing to play: the producer fell behind, and
            # the user hears a gap. Counted, never hidden.
            self.stats.underruns += 1
            self.log.emit(Ev.SINK_UNDERRUN, source=self.name, reason="starved")

        draining = not self._pending and not self._open
        if self._hw and (len(self._hw) > self.hw_buffer_frames or draining):
            self._play(self._hw.popleft())

        if (
            not self._hw
            and not self._pending
            and not self._open
            and not self._drained.is_set()
        ):
            self._finish()

    def _play(self, frame: Frame) -> None:
        if not self._started:
            self._started = True
            self.first_frame.set()
            self.log.emit(
                Ev.SINK_FIRST_FRAME,
                source=self.name,
                char_start=frame.char_start,
                frame_seq=frame.seq,
            )
        self.played.append(frame)
        self._last_played = frame
        self.stats.frames_played += 1

    def _finish(self) -> None:
        if self._started:
            self.log.emit(
                Ev.SINK_LAST_FRAME,
                source=self.name,
                char_end=self.spoken_char_end,
                frames_played=self.stats.frames_played,
            )
        self._started = False
        self._drained.set()


__all__ = ["PlaybackSink", "FlushPoint", "SinkStats"]
