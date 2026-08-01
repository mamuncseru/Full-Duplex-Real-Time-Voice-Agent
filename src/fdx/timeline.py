"""Per-turn swimlanes: what happened, when, and what got thrown away.

A latency table tells you a turn took 612 ms. It does not tell you that the LLM
was still generating when the user cut in, that 2.4 seconds of synthesised audio
was discarded, or that the sentence stopped mid-word. Those are the things this
project is about, and they are far easier to see on a time axis than in a
column of numbers.

Each lane is one stage, drawn on a shared millisecond scale so vertical
alignment means simultaneity:

    user  ▁▁████████▁▁▁▁▁▁          the interlocutor (ground truth)
    stt   ░░░░····p··p··P           partials, then the final hypothesis
    llm            ·▸ttttt×         first token, tokens, cancellation
    tts               ▸▓▓▓×         first frame, synthesis, cancellation
    out                ♪♪♪♪╳        what the user actually heard

Non-ASCII is used sparingly and every glyph is documented in ``LEGEND`` so the
output stays readable in a plain terminal.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from .events import Ev, EventLog
from .metrics import SessionMetrics, TurnMetrics

# -- glyphs -------------------------------------------------------------------
G_SILENCE = "▁"  # ▁ mic open, no speech
G_SPEECH = "█"  # █ user speaking (ground truth)
G_BUFFER = "░"  # ░ audio buffered by the recogniser
G_PARTIAL = "·"  # · a partial hypothesis
G_FINAL = "P"  # the final hypothesis
G_TOKEN = "t"  # an LLM text piece
G_START = "▸"  # ▸ first output of a stage
G_AUDIO = "▓"  # ▓ synthesised audio
G_HEARD = "♪"  # ♪ audio the user actually heard
G_CANCEL = "×"  # × generation/synthesis cancelled
G_CUT = "╳"  # ╳ playback cut off mid-sentence

LEGEND = (
    f"{G_SPEECH} user speech   {G_SILENCE} silence   {G_BUFFER} buffered   "
    f"{G_PARTIAL} partial   {G_FINAL} final\n"
    f"{G_START} first output   {G_TOKEN} token   {G_AUDIO} synthesised   "
    f"{G_HEARD} heard   {G_CANCEL} cancelled   {G_CUT} cut off"
)

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
COLORS = {
    "user": "\033[36m",
    "stt": "\033[35m",
    "llm": "\033[33m",
    "tts": "\033[32m",
    "out": "\033[94m",
    "cut": "\033[91m",
    "ok": "\033[92m",
}


@dataclass
class Lane:
    name: str
    cells: list[str]
    color: str = ""


class TurnTimeline:
    """Renders one turn's events onto a fixed-width millisecond grid."""

    def __init__(self, t0: float, t1: float, width: int = 72, color: bool = True):
        self.t0 = t0
        self.t1 = max(t1, t0 + 1e-6)
        self.width = width
        self.color = color
        self.ms_per_cell = (self.t1 - self.t0) * 1000.0 / width

    def _col(self, t: float) -> int:
        frac = (t - self.t0) / (self.t1 - self.t0)
        return max(0, min(self.width - 1, int(frac * self.width)))

    def _blank(self) -> list[str]:
        return [" "] * self.width

    def render(self, log: EventLog, turn: int, metrics: TurnMetrics | None) -> str:
        lanes = [
            self._user_lane(log),
            self._stt_lane(log, turn),
            self._llm_lane(log, turn),
            self._tts_lane(log, turn),
            self._out_lane(log, turn),
        ]
        out = [self._header(turn, metrics)]
        for lane in lanes:
            body = "".join(lane.cells)
            if self.color and lane.color:
                body = f"{lane.color}{body}{RESET}"
            out.append(f"  {lane.name:<5}|{body}|")
        out.append(self._axis())
        if metrics is not None:
            out.append(self._numbers(metrics))
        return "\n".join(out)

    # -- lanes ----------------------------------------------------------------

    def _user_lane(self, log: EventLog) -> Lane:
        cells = [G_SILENCE] * self.width
        for onset in log.select(Ev.USER_SPEECH_ONSET):
            offs = [
                e
                for e in log.select(Ev.USER_SPEECH_OFFSET)
                if e.t >= onset.t and e.data.get("turn_index") == onset.data.get("turn_index")
            ]
            end = offs[0].t if offs else self.t1
            if end < self.t0 or onset.t > self.t1:
                continue
            for c in range(self._col(max(onset.t, self.t0)), self._col(min(end, self.t1)) + 1):
                cells[c] = G_SPEECH
        return Lane("user", cells, COLORS["user"])

    def _stt_lane(self, log: EventLog, turn: int) -> Lane:
        cells = self._blank()
        for e in log.select(Ev.USER_SPEECH_ONSET):
            if self.t0 <= e.t <= self.t1:
                for c in range(self._col(e.t), self.width):
                    cells[c] = G_BUFFER
        for e in log.select(Ev.ASR_PARTIAL):
            if self.t0 <= e.t <= self.t1:
                cells[self._col(e.t)] = G_PARTIAL
        for e in log.select(Ev.ASR_FINAL):
            if self.t0 <= e.t <= self.t1:
                cells[self._col(e.t)] = G_FINAL
        return Lane("stt", cells, COLORS["stt"])

    def _llm_lane(self, log: EventLog, turn: int) -> Lane:
        cells = self._blank()
        first = log.first(Ev.LLM_FIRST_TOKEN, turn)
        done = log.first(Ev.LLM_DONE, turn)
        cancel = log.first(Ev.CANCEL_ISSUED, turn)
        if first is not None:
            end = (done or cancel)
            stop = self._col(end.t) if end is not None else self.width - 1
            for c in range(self._col(first.t), stop + 1):
                cells[c] = G_TOKEN
            cells[self._col(first.t)] = G_START
            if cancel is not None and done is None:
                cells[self._col(cancel.t)] = G_CANCEL
        return Lane("llm", cells, COLORS["llm"])

    def _tts_lane(self, log: EventLog, turn: int) -> Lane:
        cells = self._blank()
        first = log.first(Ev.TTS_FIRST_FRAME, turn)
        flush = log.first(Ev.SINK_FLUSHED, turn)
        last = log.last(Ev.SINK_LAST_FRAME, turn)
        if first is not None:
            end = flush or last
            stop = self._col(end.t) if end is not None else self.width - 1
            for c in range(self._col(first.t), stop + 1):
                cells[c] = G_AUDIO
            cells[self._col(first.t)] = G_START
            if flush is not None:
                cells[self._col(flush.t)] = G_CANCEL
        return Lane("tts", cells, COLORS["tts"])

    def _out_lane(self, log: EventLog, turn: int) -> Lane:
        cells = self._blank()
        first = log.first(Ev.SINK_FIRST_FRAME, turn)
        last = log.last(Ev.SINK_LAST_FRAME, turn)
        flush = log.first(Ev.SINK_FLUSHED, turn)
        if first is not None:
            end = last or flush
            stop = self._col(end.t) if end is not None else self.width - 1
            for c in range(self._col(first.t), stop + 1):
                cells[c] = G_HEARD
            if flush is not None and last is not None:
                cells[self._col(last.t)] = G_CUT
        color = COLORS["cut"] if flush is not None else COLORS["out"]
        return Lane("out", cells, color)

    # -- chrome ---------------------------------------------------------------

    def _header(self, turn: int, m: TurnMetrics | None) -> str:
        text = (m.user_text if m else "")[:52]
        tag = f"turn {turn}"
        if m is not None and m.interrupted:
            tag += " (interrupted)"
        head = f"{tag}  “{text}”"
        return f"{BOLD}{head}{RESET}" if self.color else head

    def _axis(self) -> str:
        span_ms = (self.t1 - self.t0) * 1000.0
        left = "0"
        right = f"{span_ms:.0f}ms"
        pad = max(1, self.width - len(left) - len(right))
        line = f"       {left}{'-' * pad}{right}"
        return f"{DIM}{line}{RESET}" if self.color else line

    def _numbers(self, m: TurnMetrics) -> str:
        parts = []
        if m.first_audio_ms is not None:
            ok = m.first_audio_ms < 1000.0
            mark = "✓" if ok else "✗"
            col = COLORS["ok"] if ok else COLORS["cut"]
            val = f"first audio {m.first_audio_ms:.0f}ms {mark}"
            parts.append(f"{col}{val}{RESET}" if self.color else val)
        stages = [
            ("endpoint", m.endpoint_ms),
            ("asr", m.asr_final_ms),
            ("llm", m.llm_first_token_ms),
            ("tts", m.tts_first_frame_ms),
            ("sink", m.sink_ms),
        ]
        breakdown = " + ".join(f"{n} {v:.0f}" for n, v in stages if v is not None)
        if breakdown:
            parts.append(f"({breakdown})")
        if m.interrupted:
            bits = []
            if m.barge_in_detect_ms is not None:
                bits.append(f"detect {m.barge_in_detect_ms:.0f}ms")
            if m.stop_ms is not None:
                bits.append(f"stop {m.stop_ms:.0f}ms")
            bits.append(f"heard {m.spoken_chars}/{m.generated_chars} chars")
            if m.wasted_audio_ms:
                bits.append(f"discarded {m.wasted_audio_ms:.0f}ms audio")
            if m.divergence_chars:
                d = f"DIVERGENCE {m.divergence_chars} chars"
                bits.append(f"{COLORS['cut']}{d}{RESET}" if self.color else d)
            parts.append("| " + ", ".join(bits))
        return "       " + "  ".join(parts)


def render_session(
    log: EventLog, metrics: SessionMetrics, width: int = 72, color: bool = True
) -> str:
    """Every turn, plus a session summary."""
    by_turn = {m.turn: m for m in metrics.turns}
    blocks: list[str] = []
    for turn in log.turns():
        if turn == 0:
            continue
        events = log.select(turn=turn)
        if not events:
            continue
        # Start the window at the user speech that caused the turn, so the
        # endpoint wait is visible rather than cropped out of frame.
        start = events[0].t
        offsets = [e for e in log.select(Ev.USER_SPEECH_ONSET) if e.t <= start]
        if offsets:
            start = offsets[-1].t
        end = events[-1].t
        blocks.append(TurnTimeline(start, end, width, color).render(log, turn, by_turn.get(turn)))
    blocks.append(_summary(metrics, color))
    return "\n\n".join(blocks)


def _summary(m: SessionMetrics, color: bool) -> str:
    s = m.summary()
    fa = s["first_audio_ms"]
    bi = s["barge_in"]
    lines = [
        f"{BOLD}session{RESET}  arm={m.policy}  dialogue={m.dialogue}  clock={m.clock}"
        if color
        else f"session  arm={m.policy}  dialogue={m.dialogue}  clock={m.clock}",
        f"  first audio     median {fa['median']}ms   p95 {fa['p95']}ms",
        f"  stages (median) {s['stage_median_ms']}",
        f"  barge-in        {bi['interrupted_turns']} interrupted, "
        f"stop median {bi['stop_ms_median']}ms, "
        f"false {bi['false']}, missed {bi['missed']}",
        f"  grounding       divergence {s['grounding']['total_divergence_chars']} chars "
        f"in {s['grounding']['turns_with_divergence']} turn(s)",
        f"  waste           {s['waste']['audio_ms']:.0f}ms audio discarded",
        f"  real-time       {s['realtime']['underruns']} under-runs, "
        f"{s['realtime']['late_ticks']} late ticks",
    ]
    if not m.reportable:
        note = (
            "  NOTE            not reportable: "
            f"clock={m.clock}, mock backends. Latency here reflects the "
            "Phase 0f calibration constants, not a measurement."
        )
        lines.append(f"{DIM}{note}{RESET}" if color else note)
    return "\n".join(lines)


def supports_color(stream=None) -> bool:
    stream = stream or sys.stdout
    return hasattr(stream, "isatty") and stream.isatty()


__all__ = ["render_session", "TurnTimeline", "LEGEND", "supports_color"]
