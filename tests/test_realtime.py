"""Wall-clock behaviour. Excluded from the default run; ~30 s.

    pytest -m realtime

The virtual clock proves the *logic* is right. It cannot prove the system keeps
up, because it advances to whatever deadline the code asks for -- a pipeline that
took a full second per frame would look perfect. These tests are the only place
real-time behaviour is checked, so they assert the two things the virtual clock
structurally cannot: that audio comes out on schedule, and that a session takes
about as long as the speech in it.
"""

import asyncio

import pytest

from fdx.clock import RealClock
from fdx.dialogues import BARGE_IN, CLEAN
from fdx.metrics import compute
from fdx.orchestrator.policy import ARMS
from fdx.runner import run_session

pytestmark = pytest.mark.realtime


def _run(arm: str, dialogue):
    result = asyncio.run(run_session(RealClock(), ARMS[arm], dialogue))
    return result, compute(result.log, result.sink_stats, result.is_mock)


def test_playback_keeps_its_schedule_under_a_real_loop():
    """Contract #3. Under-runs and late ticks are bugs in our own scheduling --
    Phase 0f showed no model here is slow enough to cause them."""
    result, _ = _run("duplex-fast", CLEAN)
    assert result.sink_stats["underruns"] == 0
    assert result.sink_stats["late_ticks"] == 0
    assert result.sink_stats["max_lateness_ms"] < 20.0


def test_the_microphone_bus_never_drops_a_frame_for_a_live_consumer():
    result, _ = _run("duplex-fast", CLEAN)
    for name, s in result.bus_stats["subscribers"].items():
        assert s["dropped"] == 0, f"{name} fell behind the audio bus"


def test_sub_second_first_audio_holds_on_the_wall_clock():
    """The headline claim, measured rather than calculated.

    Still not *reportable* -- the backends are mocks -- but the orchestration,
    scheduling and event-loop overhead around them are real, and those are what
    the virtual clock hides.
    """
    _, m = _run("duplex-fast", CLEAN)
    assert m.median("first_audio_ms") < 1000.0
    assert m.p95("first_audio_ms") < 1000.0
    for t in m.turns:
        assert t.hit_sub_second


def test_real_clock_overhead_stays_small_against_the_calibrated_profile():
    """The wall clock should track the virtual one closely. A large gap means
    the orchestrator is adding latency the calibration cannot account for."""
    from fdx.runner import run_virtual_session

    _, real = _run("duplex-fast", CLEAN)
    virtual = compute(
        (v := run_virtual_session("duplex-fast", "clean")).log, v.sink_stats, v.is_mock
    )
    overhead = real.median("first_audio_ms") - virtual.median("first_audio_ms")
    assert -5.0 < overhead < 120.0, f"orchestration overhead {overhead:.1f}ms"


def test_barge_in_stops_quickly_in_real_time():
    result, m = _run("duplex-fast", BARGE_IN)
    turn = m.turns[0]
    assert turn.interrupted
    assert turn.stop_ms < 400.0
    assert result.sink_stats["underruns"] == 0


def test_a_session_takes_about_as_long_as_the_speech_in_it():
    """A real-time system must not run faster than real time; if it does, the
    audio path is not actually being paced."""
    result, _ = _run("duplex-fast", CLEAN)
    span = result.log[-1].t - result.log[0].t
    assert span > 5.0
