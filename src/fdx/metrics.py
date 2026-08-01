"""Every metric, derived from the ``EventLog`` after the fact.

Contract #2 is enforced here by construction: this module is the only thing that
computes a duration, and it does so from timestamps that separate components
appended without knowing what they would be subtracted from. Nothing can exclude
its own queueing delay because nothing is asked how long it took.

The headline latency deliberately starts at the *user's true speech offset*
(`USER_SPEECH_OFFSET`, ground truth from the script) rather than at the
endpointer's decision. Measuring from the decision would let an arm buy an
arbitrarily good score by waiting longer before deciding -- the endpoint wait
would vanish from the number instead of being charged to it. Since Phase 0f
showed that wait is 54% of the budget, that choice is the difference between a
meaningful measurement and a meaningless one.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .audio.frame import FRAME_MS
from .events import Ev, EventLog


def _ms(a: float, b: float) -> float:
    return (b - a) * 1000.0


@dataclass
class TurnMetrics:
    turn: int
    user_text: str = ""

    # -- the headline ---------------------------------------------------------
    first_audio_ms: float | None = None
    """User's true speech offset -> first frame leaving the sink."""

    # -- decomposition (each measured from the previous stage) ----------------
    endpoint_ms: float | None = None
    asr_final_ms: float | None = None
    llm_first_token_ms: float | None = None
    tts_first_frame_ms: float | None = None
    sink_ms: float | None = None

    # -- interruption ---------------------------------------------------------
    interrupted: bool = False
    barge_in_detect_ms: float | None = None
    """True onset -> detection. The detector's cost."""
    stop_ms: float | None = None
    """True onset -> last audio frame. What the user experiences."""
    talkover_ms: float | None = None

    # -- correctness / waste --------------------------------------------------
    generated_chars: int = 0
    spoken_chars: int = 0
    committed_chars: int = 0
    divergence_chars: int = 0
    wasted_frames: int = 0
    wasted_audio_ms: float = 0.0

    @property
    def hit_sub_second(self) -> bool | None:
        return None if self.first_audio_ms is None else self.first_audio_ms < 1000.0


@dataclass
class SessionMetrics:
    policy: str = ""
    dialogue: str = ""
    clock: str = ""
    reportable: bool = False
    """False for virtual-clock or mock-backend runs. Latency from those is a
    property of the calibration constants, not of the system."""

    turns: list[TurnMetrics] = field(default_factory=list)
    underruns: int = 0
    late_ticks: int = 0
    false_barge_ins: int = 0
    missed_barge_ins: int = 0
    total_divergence_chars: int = 0
    unanswered_utterances: int = 0

    # -- aggregates -----------------------------------------------------------

    def _vals(self, attr: str) -> list[float]:
        return [v for t in self.turns if (v := getattr(t, attr)) is not None]

    def median(self, attr: str) -> float | None:
        v = self._vals(attr)
        return statistics.median(v) if v else None

    def p95(self, attr: str) -> float | None:
        v = sorted(self._vals(attr))
        return v[int(0.95 * (len(v) - 1))] if v else None

    def summary(self) -> dict:
        return {
            "policy": self.policy,
            "dialogue": self.dialogue,
            "clock": self.clock,
            "reportable": self.reportable,
            "turns": len(self.turns),
            "first_audio_ms": {
                "median": _r(self.median("first_audio_ms")),
                "p95": _r(self.p95("first_audio_ms")),
            },
            "stage_median_ms": {
                "endpoint": _r(self.median("endpoint_ms")),
                "asr_final": _r(self.median("asr_final_ms")),
                "llm_first_token": _r(self.median("llm_first_token_ms")),
                "tts_first_frame": _r(self.median("tts_first_frame_ms")),
                "sink": _r(self.median("sink_ms")),
            },
            "barge_in": {
                "interrupted_turns": sum(1 for t in self.turns if t.interrupted),
                "detect_ms_median": _r(self.median("barge_in_detect_ms")),
                "stop_ms_median": _r(self.median("stop_ms")),
                "stop_ms_p95": _r(self.p95("stop_ms")),
                "false": self.false_barge_ins,
                "missed": self.missed_barge_ins,
            },
            "grounding": {
                "total_divergence_chars": self.total_divergence_chars,
                "turns_with_divergence": sum(
                    1 for t in self.turns if t.divergence_chars > 0
                ),
            },
            "waste": {
                "frames": sum(t.wasted_frames for t in self.turns),
                "audio_ms": sum(t.wasted_audio_ms for t in self.turns),
            },
            "realtime": {"underruns": self.underruns, "late_ticks": self.late_ticks},
            "unanswered_utterances": self.unanswered_utterances,
        }


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


def compute(log: EventLog, sink_stats: dict | None = None, is_mock: bool = True) -> SessionMetrics:
    start = log.first(Ev.SESSION_START)
    m = SessionMetrics(
        policy=(start.data.get("policy", "") if start else ""),
        dialogue=(start.data.get("dialogue", "") if start else ""),
        clock=log.clock_kind,
        reportable=bool(log.is_real and not is_mock),
    )
    sink_stats = sink_stats or {}
    m.underruns = int(sink_stats.get("underruns", 0))
    m.late_ticks = int(sink_stats.get("late_ticks", 0))

    offsets = log.select(Ev.USER_SPEECH_OFFSET)
    onsets = log.select(Ev.USER_SPEECH_ONSET)

    for turn in log.turns():
        if turn == 0:
            continue
        tm = _turn_metrics(log, turn, offsets)
        if tm is not None:
            m.turns.append(tm)

    m.total_divergence_chars = sum(t.divergence_chars for t in m.turns)
    m.false_barge_ins = _false_barge_ins(log, onsets)
    m.missed_barge_ins = _missed_barge_ins(log, onsets)
    # Backchannels are *supposed* to go unanswered -- counting them here would
    # penalise the arms that correctly ignore them.
    real_utterances = [e for e in offsets if e.data.get("kind") != "backchannel"]
    m.unanswered_utterances = max(0, len(real_utterances) - len(log.select(Ev.ASR_FINAL)))
    return m


def _turn_metrics(log: EventLog, turn: int, offsets: list) -> TurnMetrics | None:
    ts = log.first(Ev.TURN_START, turn)
    if ts is None:
        return None
    tm = TurnMetrics(turn=turn, user_text=ts.data.get("user_text", ""))

    # The offset that *caused* this turn is the last one before its endpoint.
    endpoint = log.first(Ev.ENDPOINT_DECIDED, turn) or _last_before(
        log.select(Ev.ENDPOINT_DECIDED), ts.t
    )
    origin = _last_before(offsets, endpoint.t if endpoint else ts.t)

    first_sink = log.first(Ev.SINK_FIRST_FRAME, turn)
    if origin is not None and first_sink is not None:
        tm.first_audio_ms = _ms(origin.t, first_sink.t)

    asr = log.first(Ev.ASR_FINAL, turn) or _first_after(log.select(Ev.ASR_FINAL), ts.t - 1e-9)
    llm = log.first(Ev.LLM_FIRST_TOKEN, turn)
    tts = log.first(Ev.TTS_FIRST_FRAME, turn)

    if origin is not None and endpoint is not None:
        tm.endpoint_ms = _ms(origin.t, endpoint.t)
    if endpoint is not None and asr is not None:
        tm.asr_final_ms = _ms(endpoint.t, asr.t)
    if asr is not None and llm is not None:
        tm.llm_first_token_ms = _ms(asr.t, llm.t)
    if llm is not None and tts is not None:
        tm.tts_first_frame_ms = _ms(llm.t, tts.t)
    if tts is not None and first_sink is not None:
        tm.sink_ms = _ms(tts.t, first_sink.t)

    commit = log.last(Ev.STATE_COMMITTED, turn)
    if commit is not None:
        tm.interrupted = bool(commit.data.get("interrupted"))
        tm.generated_chars = int(commit.data.get("generated_chars", 0)) or int(
            commit.data.get("spoken_chars", 0)
        )
        tm.spoken_chars = int(commit.data.get("spoken_chars", 0))
        tm.committed_chars = int(commit.data.get("committed_chars", tm.spoken_chars))
        tm.divergence_chars = int(commit.data.get("divergence", 0))

    barge = log.first(Ev.BARGE_IN_DETECTED, turn)
    flush = log.first(Ev.SINK_FLUSHED, turn)
    last_frame = log.last(Ev.SINK_LAST_FRAME, turn)
    if barge is not None:
        # Ground truth: the onset of the utterance that did the interrupting.
        onset = _last_before(log.select(Ev.USER_SPEECH_ONSET), barge.t)
        if onset is not None:
            tm.barge_in_detect_ms = _ms(onset.t, barge.t)
            end = last_frame or flush
            if end is not None:
                tm.stop_ms = _ms(onset.t, end.t)
                tm.talkover_ms = tm.stop_ms
    if flush is not None:
        tm.wasted_frames = int(flush.data.get("frames_dropped", 0))
        tm.wasted_audio_ms = tm.wasted_frames * FRAME_MS
    return tm


def _false_barge_ins(log: EventLog, onsets: list) -> int:
    """Backchannels that stopped the agent. Ground truth from the script."""
    n = 0
    for barge in log.select(Ev.BARGE_IN_DETECTED):
        onset = _last_before(onsets, barge.t)
        if onset is not None and onset.data.get("kind") == "backchannel":
            n += 1
    return n


def _missed_barge_ins(log: EventLog, onsets: list) -> int:
    """Real interruptions the agent talked through."""
    barges = log.select(Ev.BARGE_IN_DETECTED)
    n = 0
    for onset in onsets:
        if not onset.data.get("barge_in") or onset.data.get("kind") == "backchannel":
            continue
        if not any(b.t >= onset.t for b in barges):
            n += 1
            continue
        nearest = min((b for b in barges if b.t >= onset.t), key=lambda b: b.t)
        # More than 2 s late is not a detection, it is the next turn.
        if nearest.t - onset.t > 2.0:
            n += 1
    return n


def _last_before(events: list, t: float):
    prior = [e for e in events if e.t <= t]
    return prior[-1] if prior else None


def _first_after(events: list, t: float):
    later = [e for e in events if e.t >= t]
    return later[0] if later else None


__all__ = ["compute", "SessionMetrics", "TurnMetrics"]
