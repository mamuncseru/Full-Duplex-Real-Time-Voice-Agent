import asyncio
import time

import pytest

from fdx.clock import Clock, Deadlines, RealClock, VirtualClock, run_virtual, _VirtualLoop


def test_only_real_clock_may_be_reported():
    assert RealClock().is_real is True
    assert VirtualClock().is_real is False
    assert RealClock().kind == "real"
    assert VirtualClock().kind == "virtual"


def test_virtual_time_advances_without_real_time_passing():
    async def main():
        clock = VirtualClock()
        t0 = clock.now()
        await clock.sleep(30.0)
        return clock.now() - t0

    wall_before = time.monotonic()
    elapsed_virtual = run_virtual(main())
    wall_elapsed = time.monotonic() - wall_before

    assert elapsed_virtual == pytest.approx(30.0, abs=1e-6)
    assert wall_elapsed < 1.0, "virtual sleep must not consume wall-clock time"


def test_virtual_clock_is_deterministic_across_runs():
    async def main():
        clock = VirtualClock()
        stamps = []
        for _ in range(20):
            await clock.sleep(0.02)
            stamps.append(clock.now())
        return stamps

    assert run_virtual(main()) == run_virtual(main())


def test_virtual_clock_refuses_the_default_loop():
    async def main():
        with pytest.raises(RuntimeError, match="run_virtual"):
            VirtualClock().now()

    asyncio.run(main())


def test_virtual_loop_internals_still_exist():
    """Guard on the private asyncio attributes `_VirtualLoop` overrides.

    If a future CPython renames these, the loop would silently stop advancing
    time and every virtual-clock test would measure the wrong thing. Fail here
    instead.
    """
    loop = _VirtualLoop()
    try:
        assert hasattr(loop, "_ready")
        assert hasattr(loop, "_scheduled")
        assert hasattr(loop, "_run_once")

        async def probe():
            await asyncio.sleep(5.0)
            return loop.time()

        assert loop.run_until_complete(probe()) >= 5.0
    finally:
        loop.close()


def test_deadlines_do_not_drift():
    async def main():
        clock = VirtualClock()
        sched = Deadlines(clock, 0.02)
        stamps = []
        for _ in range(50):
            await sched.tick()
            # Work that takes real (virtual) time inside the tick body.
            await clock.sleep(0.003)
            stamps.append(sched.next_deadline)
        return stamps

    stamps = run_virtual(main())
    # Deadlines stay on the original 20 ms grid despite 3 ms of work per tick;
    # sleeping *between* frames instead would have drifted by 150 ms by now.
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert all(g == pytest.approx(0.02, abs=1e-9) for g in gaps)


def test_deadlines_skip_rather_than_burst():
    """Contract #3: a stall abandons missed ticks, it does not fire them late."""

    async def main():
        clock = VirtualClock()
        sched = Deadlines(clock, 0.02)
        await sched.tick()  # fires at t0; next deadline is t0 + 20ms
        await clock.sleep(0.105)  # stall to t0 + 105ms, through 5 deadlines
        late, skipped = await sched.tick()
        # The next tick after re-anchoring must be in the future, not backlogged.
        return late, skipped, sched.next_deadline - clock.now()

    late, skipped, ahead = run_virtual(main())
    assert late == pytest.approx(0.085, abs=1e-6)  # 105ms - the 20ms deadline
    assert skipped == 4  # the 40/60/80/100ms deadlines are abandoned
    assert 0 < ahead <= 0.02


def test_real_clock_measures_real_elapsed_time():
    async def main():
        clock = RealClock()
        t0 = clock.now()
        await clock.sleep(0.05)
        return clock.now() - t0

    assert asyncio.run(main()) >= 0.045


def test_sleep_until_in_the_past_returns_immediately():
    async def main():
        clock = VirtualClock()
        t0 = clock.now()
        await clock.sleep_until(t0 - 5.0)
        return clock.now() - t0

    assert run_virtual(main()) == pytest.approx(0.0, abs=1e-9)


def test_clock_is_abstract():
    with pytest.raises(TypeError):
        Clock()  # type: ignore[abstract]
