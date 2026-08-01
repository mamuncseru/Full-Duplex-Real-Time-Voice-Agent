"""The single time source.

Contract #3 (real-time) and the reporting rule in the roadmap both rest on one
idea: *every* duration in this system is a difference of two readings from one
clock, and which clock you ran under is recorded in the log.

There are two implementations behind one interface:

``RealClock``
    Wall-clock monotonic time. The only clock whose logs may produce a reported
    number, because it is the only one that includes scheduling delay, GPU
    contention and GIL stalls -- i.e. the only one that measures latency a user
    would actually experience.

``VirtualClock``
    Time advances instantly to the next scheduled callback, so a 40-second
    dialogue runs in milliseconds and always produces byte-identical timings.
    Used by the test suite. ``EventLog`` stamps every record with the clock kind
    and ``metrics`` refuses to compute reported numbers from a virtual log.

The trick that makes ``VirtualClock`` work for *unmodified* async code is to
override ``loop.time()`` rather than to intercept every ``sleep``. ``asyncio``
schedules all timers against ``loop.time()``, so a loop whose clock jumps
forward to its own next deadline runs the same coroutines in the same order with
zero real delay. That means orchestrator code contains no test-mode branches.
"""

from __future__ import annotations

import asyncio
import selectors
import time
from abc import ABC, abstractmethod
from typing import Any, Coroutine, TypeVar

T = TypeVar("T")


class Clock(ABC):
    """A monotonic time source that async code can also sleep against."""

    #: ``True`` only for clocks whose readings may appear in reported results.
    is_real: bool = False

    #: Short tag persisted into every ``EventLog`` record.
    kind: str = "abstract"

    @abstractmethod
    def now(self) -> float:
        """Monotonic seconds. Only differences are meaningful."""

    def now_ns(self) -> int:
        return int(self.now() * 1e9)

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)

    async def sleep_until(self, deadline: float) -> None:
        """Sleep until ``deadline``. Returns immediately if already past.

        Returning immediately rather than raising is deliberate: a missed
        deadline is a real-time *under-run*, which the audio path records as a
        metric. Swallowing it here and reporting it there keeps the measurement
        in one place.
        """
        await self.sleep(deadline - self.now())


class RealClock(Clock):
    """Wall-clock monotonic time. The only clock that may be reported."""

    is_real = True
    kind = "real"

    def now(self) -> float:
        # Prefer the running loop's clock so that `now()` and the deadlines
        # asyncio schedules against are the same number line. Outside a loop
        # (sync setup code, analysis) fall back to the same underlying source.
        try:
            return asyncio.get_running_loop().time()
        except RuntimeError:
            return time.monotonic()


class VirtualClock(Clock):
    """Instant time. Deterministic, and never reported.

    Must be run under :func:`run_virtual`, which installs the event loop whose
    ``time()`` this reads.
    """

    is_real = False
    kind = "virtual"

    def now(self) -> float:
        loop = asyncio.get_running_loop()
        if not isinstance(loop, _VirtualLoop):
            raise RuntimeError(
                "VirtualClock requires the virtual event loop; "
                "run the coroutine with fdx.clock.run_virtual()."
            )
        return loop.time()


class _VirtualLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock jumps to its own next deadline.

    This touches three private attributes of ``BaseEventLoop`` (``_ready``,
    ``_scheduled``, ``_run_once``). They have been stable since 3.4, and
    ``tests/test_clock.py::test_virtual_loop_internals_still_exist`` fails
    loudly rather than silently mis-measuring if that ever changes.
    """

    def __init__(self) -> None:
        super().__init__(selectors.SelectSelector())
        self._vtime = 0.0

    def time(self) -> float:
        return self._vtime

    def _run_once(self) -> None:
        # Nothing is runnable right now, but a timer is pending: rather than
        # blocking the selector for that duration, move the clock to it. The
        # timeout `super()._run_once()` then computes is zero.
        if not self._ready and self._scheduled:
            when = self._scheduled[0]._when
            if when > self._vtime:
                self._vtime = when
        super()._run_once()


def run_virtual(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion under the virtual clock."""
    loop = _VirtualLoop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        try:
            _cancel_remaining(loop)
        finally:
            asyncio.set_event_loop(None)
            loop.close()


def _cancel_remaining(loop: asyncio.AbstractEventLoop) -> None:
    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
    for task in pending:
        task.cancel()
    if pending:
        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


class Deadlines:
    """A monotonic tick schedule that does not drift and does not catch up.

    The audio path needs "one frame every 20 ms" to mean *absolute* instants
    ``t0, t0+20ms, t0+40ms, ...`` rather than "sleep 20 ms between frames".
    Sleeping between frames accumulates every scheduling delay into permanent
    drift, so a session that stalls once would report all later frames as late.

    When a tick is missed the schedule *skips* the missed instants and reports
    how many were lost, rather than firing them back to back. Contract #3: a
    late frame is recorded late, never caught up.
    """

    def __init__(self, clock: Clock, period: float, start: float | None = None):
        self.clock = clock
        self.period = period
        self.t0 = clock.now() if start is None else start
        self.n = 0

    @property
    def next_deadline(self) -> float:
        return self.t0 + self.n * self.period

    async def tick(self) -> tuple[float, int]:
        """Wait for the next tick.

        Returns ``(lateness, skipped)`` -- how far past its deadline this tick
        actually fired, and how many whole periods were dropped to catch back up.
        """
        deadline = self.next_deadline
        await self.clock.sleep_until(deadline)
        now = self.clock.now()
        lateness = max(0.0, now - deadline)

        skipped = 0
        self.n += 1
        # Re-anchor onto the first grid instant strictly after `now`. Deadlines
        # that elapsed while we were stalled are abandoned, not fired late.
        while self.next_deadline <= now:
            self.n += 1
            skipped += 1
        return lateness, skipped


__all__ = [
    "Clock",
    "RealClock",
    "VirtualClock",
    "Deadlines",
    "run_virtual",
]
