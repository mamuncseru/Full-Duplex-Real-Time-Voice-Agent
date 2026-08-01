"""The uplink: one producer, many consumers, at wall-clock pace.

The microphone path fans out to at least three consumers that must all see the
same frames at the same time -- the VAD (for barge-in), the STT (for
transcription), and the recorder (for the timeline). A real audio driver hands
the same buffer to everyone and never blocks on a slow reader; it overwrites.
This mirrors that: each subscriber has a bounded queue, and a subscriber that
falls behind loses its *oldest* frames and has the loss counted against it.

Dropping rather than blocking is the whole point. If a slow STT could apply
backpressure to the bus, it would delay the VAD's view of the same audio, and
barge-in latency would silently inherit the STT's queueing delay -- exactly the
measurement error contract #2 exists to prevent.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator

from ..clock import Clock, Deadlines
from ..events import Ev, EventLog
from .frame import FRAME_SECONDS, Frame


@dataclass
class Subscriber:
    name: str
    queue: asyncio.Queue
    dropped: int = 0
    max_depth: int = 0
    received: int = 0

    async def frames(self) -> AsyncIterator[Frame]:
        """Consume until the bus closes."""
        while True:
            frame = await self.queue.get()
            if frame is None:  # close sentinel
                return
            self.received += 1
            yield frame

    def drain_nowait(self) -> list[Frame]:
        out = []
        while True:
            try:
                f = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                return out
            if f is None:
                return out
            out.append(f)


class AudioBus:
    """Fan-out transport for one direction of audio.

    ``publish`` never blocks and never awaits, so it is safe to call from a
    real-time tick.
    """

    def __init__(self, name: str = "uplink", queue_size: int = 100):
        self.name = name
        self.queue_size = queue_size
        self._subs: list[Subscriber] = []
        self._closed = False
        self.published = 0

    def subscribe(self, name: str) -> Subscriber:
        if self._closed:
            raise RuntimeError(f"bus {self.name!r} is closed")
        sub = Subscriber(name=name, queue=asyncio.Queue(maxsize=self.queue_size))
        self._subs.append(sub)
        return sub

    def publish(self, frame: Frame) -> None:
        self.published += 1
        for sub in self._subs:
            if sub.queue.full():
                # Drop the oldest so a stalled consumer sees fresh audio when it
                # wakes, rather than a backlog it will never catch up on.
                try:
                    sub.queue.get_nowait()
                    sub.dropped += 1
                except asyncio.QueueEmpty:  # pragma: no cover - race-free here
                    pass
            sub.queue.put_nowait(frame)
            sub.max_depth = max(sub.max_depth, sub.queue.qsize())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for sub in self._subs:
            if sub.queue.full():
                try:
                    sub.queue.get_nowait()
                    sub.dropped += 1
                except asyncio.QueueEmpty:  # pragma: no cover
                    pass
            sub.queue.put_nowait(None)

    @property
    def stats(self) -> dict:
        return {
            "published": self.published,
            "subscribers": {
                s.name: {
                    "received": s.received,
                    "dropped": s.dropped,
                    "max_depth": s.max_depth,
                }
                for s in self._subs
            },
        }


@dataclass
class PacedStats:
    """Real-time health of a paced source. Contract #3's evidence."""

    ticks: int = 0
    late_ticks: int = 0
    skipped_ticks: int = 0
    total_lateness: float = 0.0
    max_lateness: float = 0.0
    lateness: list[float] = field(default_factory=list)

    def record(self, late: float, skipped: int) -> None:
        self.ticks += 1
        self.skipped_ticks += skipped
        self.total_lateness += late
        self.max_lateness = max(self.max_lateness, late)
        self.lateness.append(late)
        if late > FRAME_SECONDS / 2:
            self.late_ticks += 1

    @property
    def mean_lateness(self) -> float:
        return self.total_lateness / self.ticks if self.ticks else 0.0

    def summary(self) -> dict:
        s = sorted(self.lateness)
        p95 = s[int(0.95 * (len(s) - 1))] if s else 0.0
        return {
            "ticks": self.ticks,
            "late_ticks": self.late_ticks,
            "skipped_ticks": self.skipped_ticks,
            "mean_lateness_ms": round(self.mean_lateness * 1000, 3),
            "p95_lateness_ms": round(p95 * 1000, 3),
            "max_lateness_ms": round(self.max_lateness * 1000, 3),
        }


class PacedSource:
    """Drives frames onto a bus on an absolute 20 ms schedule.

    Uses :class:`~fdx.clock.Deadlines`, so a stall produces one late tick and
    then resumes on the original grid -- it does not fire a burst to catch up,
    and it does not let the drift accumulate into every later frame.
    """

    def __init__(
        self,
        clock: Clock,
        bus: AudioBus,
        log: EventLog | None = None,
        name: str = "paced",
        period: float = FRAME_SECONDS,
    ):
        self.clock = clock
        self.bus = bus
        self.log = log
        self.name = name
        self.period = period
        self.stats = PacedStats()
        self._task: asyncio.Task | None = None

    async def run(self, frames: AsyncIterator[Frame]) -> None:
        """Publish ``frames`` one per period until exhausted."""
        sched = Deadlines(self.clock, self.period)
        async for frame in frames:
            late, skipped = await sched.tick()
            self.stats.record(late, skipped)
            if skipped and self.log is not None:
                self.log.emit(
                    Ev.SINK_UNDERRUN,
                    source=self.name,
                    skipped=skipped,
                    lateness_ms=round(late * 1000, 3),
                )
            self.bus.publish(frame)

    def start(self, frames: AsyncIterator[Frame]) -> asyncio.Task:
        self._task = asyncio.create_task(self.run(frames), name=f"paced:{self.name}")
        return self._task

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


__all__ = ["AudioBus", "Subscriber", "PacedSource", "PacedStats"]
