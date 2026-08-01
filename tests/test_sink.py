"""The sink is the authority on what the user actually heard.

Contract #1 lives here: after an interruption, conversation state is written
from ``FlushPoint.spoken_char_end``, not from the generated string. These tests
pin down the two ways that number is easy to get wrong -- truncating before
audio that the hardware buffer will still emit, and counting audio that was
synthesised but discarded.
"""

import numpy as np
import pytest

from fdx.audio.frame import FRAME_SAMPLES, Frame
from fdx.audio.sink import PlaybackSink
from fdx.clock import VirtualClock, run_virtual
from fdx.events import Ev, EventLog

REPLY = "the first is ravioli, the second is gnocchi"


def _pcm() -> np.ndarray:
    t = np.arange(FRAME_SAMPLES) / 16000.0
    return (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def tagged(n: int, text: str = REPLY) -> list[Frame]:
    """``n`` frames evenly spanning ``text``, each carrying its char span."""
    out = []
    for i in range(n):
        cs = round(i * len(text) / n)
        ce = round((i + 1) * len(text) / n)
        out.append(Frame(pcm=_pcm(), seq=i, source="reply", char_start=cs, char_end=ce))
    return out


class Rig:
    """Sink under a virtual clock, driven from mid-frame so ticks never race."""

    def __init__(self, hw_buffer_frames: int = 0):
        self.clock = VirtualClock()
        self.log = EventLog(self.clock)
        self.sink = PlaybackSink(self.clock, self.log, hw_buffer_frames=hw_buffer_frames)

    async def start(self):
        self.sink.start()
        await self.clock.sleep(0.010)  # settle to mid-frame

    async def advance(self, frames: int):
        await self.clock.sleep(0.020 * frames)


# -- basic playback -----------------------------------------------------------


def test_plays_exactly_one_frame_per_tick():
    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        for f in tagged(10):
            rig.sink.enqueue(f)
        await rig.advance(4)
        mid = rig.sink.stats.frames_played
        await rig.advance(6)
        return mid, rig.sink.stats.frames_played

    mid, end = run_virtual(main())
    assert (mid, end) == (4, 10)


def test_first_frame_event_fires_once_at_the_first_audible_frame():
    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        for f in tagged(5):
            rig.sink.enqueue(f)
        rig.sink.end_stream()
        await rig.advance(6)
        return rig.log

    log = run_virtual(main())
    assert len(log.select(Ev.SINK_FIRST_FRAME)) == 1
    assert log.first(Ev.SINK_FIRST_FRAME).data["char_start"] == 0


def test_end_stream_drains_then_reports_the_full_spoken_text():
    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        for f in tagged(5):
            rig.sink.enqueue(f)
        rig.sink.end_stream()
        await rig.sink.wait_drained()
        return rig.log, rig.sink

    log, sink = run_virtual(main())
    last = log.last(Ev.SINK_LAST_FRAME)
    assert last is not None
    assert last.data["char_end"] == len(REPLY)  # nothing was truncated
    assert last.data["frames_played"] == 5
    assert sink.stats.underruns == 0


# -- the spoken-prefix contract ----------------------------------------------


def test_flush_reports_only_what_was_heard_and_counts_the_rest_as_waste():
    """The load-bearing test. 10 frames queued, 4 heard, 6 discarded."""

    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        for f in tagged(10):
            rig.sink.enqueue(f)
        await rig.advance(4)
        point = rig.sink.flush()
        return point, rig.log

    point, log = run_virtual(main())

    assert point.frames_played == 4
    assert point.frames_dropped == 6
    assert point.frames_committed == 0  # no hardware buffer in this rig
    assert point.spoken_char_end == round(4 * len(REPLY) / 10)
    assert REPLY[: point.spoken_char_end] == "the first is ravi"
    assert point.audio_ms_heard == 80.0
    assert point.audio_ms_wasted == 120.0
    assert log.last(Ev.SINK_FLUSHED).data["spoken_char_end"] == point.spoken_char_end


def test_the_hardware_buffer_is_heard_so_it_extends_the_spoken_prefix():
    """Frames already committed to the DAC cannot be recalled. Truncating the
    transcript at the flush instant would under-report what the user heard."""

    async def main():
        rig = Rig(hw_buffer_frames=3)
        await rig.start()
        rig.sink.open_stream()
        for f in tagged(10):
            rig.sink.enqueue(f)
        await rig.advance(7)  # 3 frames sit in hardware, 4 have played
        point = rig.sink.flush()
        await rig.sink.wait_drained()
        return point, rig.sink, rig.log

    point, sink, log = run_virtual(main())

    assert point.frames_played == 4
    assert point.frames_committed == 3
    assert point.frames_dropped == 3
    # The prefix looks ahead to the last committed frame, not the last played.
    assert point.spoken_char_end == round(7 * len(REPLY) / 10)
    # ...and playback confirms it: those 3 frames really did come out.
    assert sink.stats.frames_played == 7
    assert log.last(Ev.SINK_LAST_FRAME).data["char_end"] == point.spoken_char_end


def test_hardware_buffer_delays_first_audio_by_exactly_its_depth():
    async def main():
        rig = Rig(hw_buffer_frames=2)
        await rig.start()
        t0 = rig.clock.now()
        rig.sink.open_stream()
        for f in tagged(6):
            rig.sink.enqueue(f)
        await rig.advance(8)
        first = rig.log.first(Ev.SINK_FIRST_FRAME)
        return first.t - t0

    delay = run_virtual(main())
    # tick 1 and 2 fill the buffer; tick 3 is the first audible frame.
    assert delay == pytest.approx(0.05, abs=1e-9)


def test_flush_before_any_audio_reports_nothing_heard():
    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        point = rig.sink.flush()
        await rig.advance(2)
        return point, rig.log

    point, log = run_virtual(main())
    assert point.spoken_char_end is None
    assert point.frames_played == 0
    # Nothing was ever audible, so there is no "last frame" to report.
    assert log.first(Ev.SINK_LAST_FRAME) is None


def test_flush_is_idempotent_and_leaves_the_sink_reusable():
    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        for f in tagged(6):
            rig.sink.enqueue(f)
        await rig.advance(2)
        rig.sink.flush()
        second = rig.sink.flush()
        await rig.advance(2)

        rig.sink.open_stream()  # next turn
        for f in tagged(3, "okay"):
            rig.sink.enqueue(f)
        rig.sink.end_stream()
        await rig.sink.wait_drained()
        return second, rig.sink, rig.log

    second, sink, log = run_virtual(main())
    assert second.frames_dropped == 0  # nothing left to drop
    assert sink.stats.frames_played == 5  # 2 from turn one, 3 from turn two
    assert log.last(Ev.SINK_LAST_FRAME).data["char_end"] == len("okay")
    assert len(log.select(Ev.SINK_FIRST_FRAME)) == 2  # one per turn


# -- real-time health ---------------------------------------------------------


def test_starvation_mid_utterance_is_recorded_as_an_underrun():
    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        for f in tagged(2):
            rig.sink.enqueue(f)
        await rig.advance(5)  # 3 ticks with an open stream and nothing to play
        rig.sink.enqueue(tagged(3)[2])
        rig.sink.end_stream()  # otherwise the tick after it plays starves too
        await rig.advance(2)
        return rig.sink.stats, rig.log

    stats, log = run_virtual(main())
    assert stats.underruns == 3
    assert all(e.data["reason"] == "starved" for e in log.select(Ev.SINK_UNDERRUN))
    assert stats.frames_played == 3


def test_no_underrun_before_the_first_frame_or_after_the_stream_ends():
    async def main():
        rig = Rig()
        await rig.start()
        rig.sink.open_stream()
        await rig.advance(5)  # open but nothing enqueued yet -- not an under-run
        for f in tagged(2):
            rig.sink.enqueue(f)
        await rig.advance(2)
        rig.sink.end_stream()
        await rig.advance(5)  # closed and empty -- not an under-run
        return rig.sink.stats

    assert run_virtual(main()).underruns == 0


def test_enqueue_without_open_stream_is_a_programming_error():
    rig = Rig()
    with pytest.raises(RuntimeError, match="open_stream"):
        rig.sink.enqueue(tagged(1)[0])


def test_negative_hardware_buffer_is_rejected():
    with pytest.raises(ValueError, match="hw_buffer_frames"):
        Rig(hw_buffer_frames=-1)


def test_is_speaking_reflects_pending_and_committed_audio():
    async def main():
        rig = Rig(hw_buffer_frames=2)
        await rig.start()
        assert not rig.sink.is_speaking
        rig.sink.open_stream()
        for f in tagged(4):
            rig.sink.enqueue(f)
        assert rig.sink.is_speaking
        rig.sink.end_stream()
        await rig.sink.wait_drained()
        return rig.sink.is_speaking

    assert run_virtual(main()) is False
