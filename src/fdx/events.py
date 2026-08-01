"""The event log — the single source of truth for every timestamp.

Contract #2: *no component reports its own latency.* Each stage does one thing
only, which is to append a stamped record saying what just happened. Every
duration in the results is derived afterwards, by :mod:`fdx.metrics`, from
differences between records in this log.

This matters more than it looks. The usual way a published time-to-first-token
number is wrong is that the component measured itself and started its stopwatch
after it had already been handed the input -- excluding the queueing delay in
front of it, which on a loaded box is most of the latency. A stage that can only
append ``("llm_first_token", t)`` cannot make that mistake, because it never sees
the other end of the interval.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator

from .clock import Clock


class Ev(str, Enum):
    """Every timestamped fact the system can record.

    Grouped by stage. The ``USER_*`` events are ground truth taken from the
    dialogue script, not detections -- contract #4 -- and are the left-hand side
    of both headline metrics.
    """

    SESSION_START = "session_start"
    SESSION_END = "session_end"
    TURN_START = "turn_start"
    TURN_END = "turn_end"

    # -- ground truth from the script; never a detection ----------------------
    USER_SPEECH_ONSET = "user_speech_onset"
    USER_SPEECH_OFFSET = "user_speech_offset"
    USER_UTTERANCE_DONE = "user_utterance_done"

    # -- detection ------------------------------------------------------------
    VAD_SPEECH_START = "vad_speech_start"
    VAD_SPEECH_END = "vad_speech_end"
    ENDPOINT_DECIDED = "endpoint_decided"
    BARGE_IN_DETECTED = "barge_in_detected"
    BACKCHANNEL_IGNORED = "backchannel_ignored"

    # -- recognition ----------------------------------------------------------
    ASR_PARTIAL = "asr_partial"
    ASR_FINAL = "asr_final"

    # -- reasoning ------------------------------------------------------------
    LLM_START = "llm_start"
    LLM_FIRST_TOKEN = "llm_first_token"
    LLM_TOKEN = "llm_token"
    LLM_DONE = "llm_done"
    LLM_CANCELLED = "llm_cancelled"

    # -- synthesis ------------------------------------------------------------
    TTS_START = "tts_start"
    TTS_FIRST_FRAME = "tts_first_frame"
    TTS_DONE = "tts_done"
    TTS_CANCELLED = "tts_cancelled"

    # -- playback; the only stage whose output the user actually hears --------
    SINK_FIRST_FRAME = "sink_first_frame"
    SINK_LAST_FRAME = "sink_last_frame"
    SINK_UNDERRUN = "sink_underrun"
    SINK_FLUSHED = "sink_flushed"

    # -- control --------------------------------------------------------------
    CANCEL_ISSUED = "cancel_issued"
    STATE_COMMITTED = "state_committed"


@dataclass(frozen=True, slots=True)
class Event:
    t: float
    """Monotonic seconds from the session's clock."""

    type: Ev
    turn: int
    seq: int
    """Append order. Breaks ties when two events share a timestamp, which the
    virtual clock produces constantly and the real clock produces occasionally."""

    source: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "t": round(self.t, 9),
            "type": self.type.value,
            "turn": self.turn,
            "seq": self.seq,
            "source": self.source,
            "data": self.data,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Event":
        return cls(
            t=d["t"],
            type=Ev(d["type"]),
            turn=d["turn"],
            seq=d["seq"],
            source=d.get("source", ""),
            data=d.get("data", {}),
        )


class EventLog:
    """Append-only, time-ordered, single-clock.

    Records are appended in real time and read back after the run. Appends are
    O(1) and allocation-light because they happen on the audio path -- a log that
    stalls the event loop would corrupt the very numbers it exists to collect.
    """

    def __init__(self, clock: Clock, session_id: str = ""):
        self.clock = clock
        self.session_id = session_id
        self.clock_kind = clock.kind
        self.is_real = clock.is_real
        self._events: list[Event] = []
        self._seq = 0
        self._turn = 0

    # -- writing --------------------------------------------------------------

    @property
    def turn(self) -> int:
        return self._turn

    def set_turn(self, turn: int) -> None:
        self._turn = turn

    def emit(self, type: Ev, source: str = "", **data: Any) -> Event:
        """Stamp and append. The only way anything enters the log."""
        ev = Event(
            t=self.clock.now(),
            type=type,
            turn=self._turn,
            seq=self._seq,
            source=source,
            data=data,
        )
        self._seq += 1
        self._events.append(ev)
        return ev

    # -- reading --------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)

    def __getitem__(self, i: int) -> Event:
        return self._events[i]

    def select(
        self,
        type: Ev | Iterable[Ev] | None = None,
        turn: int | None = None,
    ) -> list[Event]:
        types = {type} if isinstance(type, Ev) else (set(type) if type else None)
        return [
            e
            for e in self._events
            if (types is None or e.type in types) and (turn is None or e.turn == turn)
        ]

    def first(self, type: Ev, turn: int | None = None) -> Event | None:
        for e in self._events:
            if e.type is type and (turn is None or e.turn == turn):
                return e
        return None

    def last(self, type: Ev, turn: int | None = None) -> Event | None:
        for e in reversed(self._events):
            if e.type is type and (turn is None or e.turn == turn):
                return e
        return None

    def turns(self) -> list[int]:
        return sorted({e.turn for e in self._events})

    def between(self, t0: float, t1: float) -> list[Event]:
        """Events with ``t0 <= t < t1``. Used by the timeline renderer."""
        times = [e.t for e in self._events]  # already non-decreasing
        lo = bisect_left(times, t0)
        return [e for e in self._events[lo:] if e.t < t1]

    # -- persistence ----------------------------------------------------------

    def write_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            fh.write(
                json.dumps(
                    {
                        "_meta": True,
                        "session_id": self.session_id,
                        "clock": self.clock_kind,
                        "is_real": self.is_real,
                        "n_events": len(self._events),
                    }
                )
                + "\n"
            )
            for e in self._events:
                fh.write(json.dumps(e.to_json()) + "\n")
        return path

    @classmethod
    def read_jsonl(cls, path: str | Path) -> "ReplayLog":
        events: list[Event] = []
        meta: dict[str, Any] = {}
        with Path(path).open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if d.get("_meta"):
                    meta = d
                    continue
                events.append(Event.from_json(d))
        return ReplayLog(events, meta)


class ReplayLog(EventLog):
    """An ``EventLog`` restored from disk, for analysis.

    Read-only: it has no clock, so it cannot append. Analysis code takes an
    ``EventLog`` and works identically on either.
    """

    def __init__(self, events: list[Event], meta: dict[str, Any]):
        self._events = events
        self._seq = len(events)
        self._turn = 0
        self.session_id = meta.get("session_id", "")
        self.clock_kind = meta.get("clock", "unknown")
        self.is_real = bool(meta.get("is_real", False))
        self.clock = None  # type: ignore[assignment]

    def emit(self, *a: Any, **k: Any) -> Event:  # pragma: no cover - guard
        raise RuntimeError("ReplayLog is read-only")


__all__ = ["Ev", "Event", "EventLog", "ReplayLog"]
