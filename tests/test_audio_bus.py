import asyncio

import numpy as np
import pytest

from fdx.audio.bus import AudioBus, PacedSource
from fdx.audio.frame import (
    FRAME_SAMPLES,
    FRAME_SECONDS,
    Frame,
    frames_to_pcm,
    pcm_to_frames,
)
from fdx.clock import VirtualClock, run_virtual
from fdx.events import Ev, EventLog


def _tone(n_samples: int, amp: int = 8000) -> np.ndarray:
    t = np.arange(n_samples) / 16000.0
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


# -- Frame --------------------------------------------------------------------


def test_frame_rejects_wrong_shape_or_dtype():
    with pytest.raises(ValueError, match="frame must be"):
        Frame(pcm=np.zeros(100, dtype=np.int16), seq=0)
    with pytest.raises(ValueError, match="frame must be"):
        Frame(pcm=np.zeros(FRAME_SAMPLES, dtype=np.float32), seq=0)


def test_silence_and_rms():
    assert Frame.silence(0).is_silence
    assert Frame.silence(0).rms == 0.0
    assert Frame.silence(0).dbfs == -100.0
    loud = Frame(pcm=_tone(FRAME_SAMPLES), seq=0)
    assert loud.rms > 0.1
    assert -30 < loud.dbfs < 0
    assert not loud.is_silence


def test_pcm_to_frames_pads_the_tail_and_roundtrips():
    pcm = _tone(FRAME_SAMPLES * 3 + 100)
    frames = list(pcm_to_frames(pcm, source="u1"))
    assert len(frames) == 4
    assert all(f.pcm.shape == (FRAME_SAMPLES,) for f in frames)
    assert [f.seq for f in frames] == [0, 1, 2, 3]
    assert [f.sample_index for f in frames] == [0, 320, 640, 960]
    out = frames_to_pcm(frames)
    assert np.array_equal(out[: len(pcm)], pcm)
    assert not out[len(pcm) :].any()  # tail is zero padding


def test_char_spans_ride_along_for_the_spoken_prefix_contract():
    pcm = _tone(FRAME_SAMPLES * 3)
    spans = [(0, 4), (4, 9), (9, 15)]
    frames = list(pcm_to_frames(pcm, char_spans=spans))
    assert [(f.char_start, f.char_end) for f in frames] == spans


# -- AudioBus -----------------------------------------------------------------


def test_bus_fans_out_the_same_frames_to_every_subscriber():
    async def main():
        bus = AudioBus()
        vad = bus.subscribe("vad")
        stt = bus.subscribe("stt")
        for f in pcm_to_frames(_tone(FRAME_SAMPLES * 5)):
            bus.publish(f)
        bus.close()
        return [f.seq async for f in vad.frames()], [f.seq async for f in stt.frames()]

    a, b = run_virtual(main())
    assert a == b == [0, 1, 2, 3, 4]


def test_a_slow_subscriber_drops_its_oldest_and_never_blocks_the_others():
    """A stalled STT must not delay the VAD's view of the same audio -- that is
    how barge-in latency would silently inherit STT queueing delay."""

    async def main():
        clock = VirtualClock()
        bus = AudioBus(queue_size=4)
        slow = bus.subscribe("slow")  # never reads
        fast = bus.subscribe("fast")

        got_fast: list[int] = []

        async def consume():
            async for f in fast.frames():
                got_fast.append(f.seq)

        reader = asyncio.create_task(consume())
        for f in pcm_to_frames(_tone(FRAME_SAMPLES * 10)):
            bus.publish(f)
            await clock.sleep(0.02)  # real-time pacing; the fast reader keeps up
        bus.close()
        await reader
        return slow, got_fast

    slow, got_fast = run_virtual(main())
    assert got_fast == list(range(10))  # unaffected by the slow peer
    assert slow.dropped == 7  # 10 frames + close sentinel through a depth-4 queue
    assert slow.queue.qsize() == 4


def test_publish_after_close_is_rejected_at_subscribe_time():
    bus = AudioBus()
    bus.close()
    with pytest.raises(RuntimeError, match="closed"):
        bus.subscribe("late")


# -- PacedSource --------------------------------------------------------------


def test_paced_source_emits_one_frame_per_period_on_the_grid():
    async def main():
        clock = VirtualClock()
        bus = AudioBus()
        sub = bus.subscribe("rec")
        src = PacedSource(clock, bus, name="mic")

        async def gen():
            for f in pcm_to_frames(_tone(FRAME_SAMPLES * 25)):
                yield f

        t0 = clock.now()
        await src.run(gen())
        bus.close()
        got = [f.seq async for f in sub.frames()]
        return got, clock.now() - t0, src.stats

    got, elapsed, stats = run_virtual(main())
    assert got == list(range(25))
    # 25 frames on a 20 ms grid, first at t0: last lands at t0 + 24*20ms.
    assert elapsed == pytest.approx(24 * FRAME_SECONDS, abs=1e-9)
    assert stats.ticks == 25
    assert stats.late_ticks == 0
    assert stats.skipped_ticks == 0


def test_paced_source_records_a_stall_as_lateness_and_logs_an_underrun():
    async def main():
        clock = VirtualClock()
        log = EventLog(clock)
        bus = AudioBus()
        bus.subscribe("rec")
        src = PacedSource(clock, bus, log=log, name="mic")

        async def gen():
            for i, f in enumerate(pcm_to_frames(_tone(FRAME_SAMPLES * 6))):
                if i == 3:
                    await clock.sleep(0.1)  # stall the producer mid-stream
                yield f

        await src.run(gen())
        return src.stats, log

    stats, log = run_virtual(main())
    assert stats.ticks == 6
    assert stats.late_ticks == 1
    assert stats.skipped_ticks >= 3
    # The stall began just after the 40ms tick, so the 60ms deadline was missed
    # by 80ms -- not by the full 100ms of the sleep.
    assert stats.max_lateness == pytest.approx(0.08, abs=1e-6)
    underruns = log.select(Ev.SINK_UNDERRUN)
    assert len(underruns) == 1
    assert underruns[0].data["skipped"] >= 3


def test_paced_source_runs_at_real_time_on_the_real_clock():
    """The number that matters is wall-clock: 20 frames must take ~380 ms."""
    from fdx.clock import RealClock

    async def main():
        clock = RealClock()
        bus = AudioBus()
        sub = bus.subscribe("rec")
        src = PacedSource(clock, bus, name="mic")

        async def gen():
            for f in pcm_to_frames(_tone(FRAME_SAMPLES * 20)):
                yield f

        t0 = clock.now()
        await src.run(gen())
        bus.close()
        got = [f.seq async for f in sub.frames()]
        return got, clock.now() - t0, src.stats

    got, elapsed, stats = asyncio.run(main())
    assert len(got) == 20
    assert 0.35 < elapsed < 0.55
    assert stats.late_ticks == 0
