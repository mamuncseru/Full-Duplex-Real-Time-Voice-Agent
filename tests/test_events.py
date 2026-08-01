import pytest

from fdx.clock import RealClock, VirtualClock, run_virtual
from fdx.events import Ev, Event, EventLog, ReplayLog


def _log() -> EventLog:
    return EventLog(VirtualClock(), session_id="t")


def test_emit_stamps_from_the_logs_clock():
    async def main():
        log = _log()
        log.emit(Ev.TURN_START)
        await log.clock.sleep(0.25)
        log.emit(Ev.LLM_FIRST_TOKEN, source="llm")
        return log

    log = run_virtual(main())
    a, b = list(log)
    assert b.t - a.t == pytest.approx(0.25, abs=1e-9)
    assert b.source == "llm"


def test_seq_breaks_ties_at_identical_timestamps():
    """The virtual clock produces identical stamps constantly; order must hold."""

    async def main():
        log = _log()
        for _ in range(5):
            log.emit(Ev.LLM_TOKEN)
        return log

    log = run_virtual(main())
    assert [e.t for e in log] == [log[0].t] * 5
    assert [e.seq for e in log] == [0, 1, 2, 3, 4]


def test_turn_tagging_and_selection():
    async def main():
        log = _log()
        for turn in (0, 1, 2):
            log.set_turn(turn)
            log.emit(Ev.TURN_START)
            log.emit(Ev.ASR_FINAL, text=f"u{turn}")
            log.emit(Ev.TURN_END)
        return log

    log = run_virtual(main())
    assert log.turns() == [0, 1, 2]
    assert len(log.select(Ev.ASR_FINAL)) == 3
    assert log.select(Ev.ASR_FINAL, turn=1)[0].data["text"] == "u1"
    assert len(log.select([Ev.TURN_START, Ev.TURN_END])) == 6


def test_first_and_last():
    async def main():
        log = _log()
        log.emit(Ev.LLM_TOKEN, i=0)
        log.emit(Ev.LLM_TOKEN, i=1)
        log.emit(Ev.LLM_TOKEN, i=2)
        return log

    log = run_virtual(main())
    assert log.first(Ev.LLM_TOKEN).data["i"] == 0
    assert log.last(Ev.LLM_TOKEN).data["i"] == 2
    assert log.first(Ev.TTS_DONE) is None


def test_between_returns_a_half_open_window():
    async def main():
        log = _log()
        for _ in range(10):
            log.emit(Ev.LLM_TOKEN)
            await log.clock.sleep(0.1)
        return log

    log = run_virtual(main())
    t0 = log[0].t
    window = log.between(t0 + 0.2, t0 + 0.5)
    assert [round(e.t - t0, 6) for e in window] == [0.2, 0.3, 0.4]


def test_jsonl_roundtrip_preserves_everything(tmp_path):
    async def main():
        log = EventLog(VirtualClock(), session_id="sess-1")
        log.set_turn(3)
        log.emit(Ev.ASR_PARTIAL, source="stt", text="hello wor", stable=False)
        await log.clock.sleep(0.05)
        log.emit(Ev.SINK_FIRST_FRAME, source="sink", char_start=0)
        return log

    log = run_virtual(main())
    path = log.write_jsonl(tmp_path / "events.jsonl")
    back = EventLog.read_jsonl(path)

    assert isinstance(back, ReplayLog)
    assert back.session_id == "sess-1"
    assert len(back) == len(log)
    for a, b in zip(log, back):
        assert (a.type, a.turn, a.seq, a.source, a.data) == (
            b.type,
            b.turn,
            b.seq,
            b.source,
            b.data,
        )
        assert a.t == pytest.approx(b.t, abs=1e-9)


def test_log_records_which_clock_produced_it(tmp_path):
    """Contract: reported numbers come only from a real clock, so the log has
    to carry that fact all the way to disk for analysis to enforce it."""
    virt = EventLog(VirtualClock())
    real = EventLog(RealClock())
    assert (virt.clock_kind, virt.is_real) == ("virtual", False)
    assert (real.clock_kind, real.is_real) == ("real", True)

    real.emit(Ev.SESSION_START)
    back = EventLog.read_jsonl(real.write_jsonl(tmp_path / "r.jsonl"))
    assert back.is_real is True and back.clock_kind == "real"


def test_replay_log_is_read_only(tmp_path):
    log = EventLog(RealClock())
    log.emit(Ev.SESSION_START)
    back = EventLog.read_jsonl(log.write_jsonl(tmp_path / "r.jsonl"))
    with pytest.raises(RuntimeError, match="read-only"):
        back.emit(Ev.SESSION_END)


def test_event_json_is_stable():
    e = Event(t=1.5, type=Ev.LLM_FIRST_TOKEN, turn=2, seq=7, source="llm", data={"n": 1})
    assert Event.from_json(e.to_json()) == e
