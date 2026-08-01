"""The arms.

Each arm is a set of knob positions, not a separate code path. That is the point:
`duplex-fast` and `duplex-fast-naive-state` differ in exactly one field, so any
difference in their results is attributable to that field and nothing else. If
the arms were separate implementations, a grounding-probe difference could always
be blamed on an incidental bug.

Phase 0f fixed which knob matters. The endpoint wait was 54% of the latency
budget -- more than all three models combined -- so `endpoint_silence_ms` is the
primary sweep axis and everything else is secondary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..state import StatePolicy


@dataclass(frozen=True)
class Policy:
    name: str

    full_duplex: bool = True
    """Whether the agent listens while it speaks. ``False`` is the classic
    push-to-talk pipeline and cannot barge in at all."""

    # -- when the user's turn is over -----------------------------------------
    endpoint_silence_ms: float = 700.0
    """Silence required before the turn is declared over. The dominant latency
    term, and the one that trades directly against cutting the user off."""

    oracle_endpoint: bool = False
    """Use the script's true speech offset. Ceiling only; never a headline."""

    # -- when to start thinking ------------------------------------------------
    llm_start: str = "final"
    """``final`` waits for the settled transcript. ``stable_partial`` starts on
    the stable prefix of a partial and gambles that it will not change."""

    # -- when to start speaking ------------------------------------------------
    tts_commit: str = "sentence"
    """``whole`` | ``sentence`` | ``clause``. Finer granularity starts audio
    sooner and throws away more when the user interrupts."""

    # -- interruption ----------------------------------------------------------
    barge_in_confirm_ms: float = 300.0
    """Speech that must be sustained before the agent stops. Short values react
    fast and stop for coughs; long values are calm and talk over people."""

    backchannel_max_ms: float = 0.0
    """Utterances shorter than this never interrupt. 0 disables the check, so
    every "mhm" stops the agent."""

    # -- what to remember ------------------------------------------------------
    state_policy: StatePolicy = StatePolicy.SPOKEN_PREFIX

    # -- detector --------------------------------------------------------------
    vad_threshold_dbfs: float = -45.0
    vad_onset_frames: int = 2
    vad_hangover_frames: int = 6

    @property
    def is_oracle(self) -> bool:
        return self.oracle_endpoint

    def with_(self, **kw) -> "Policy":
        return replace(self, **kw)


HALF_DUPLEX = Policy(
    name="half-duplex",
    full_duplex=False,
    endpoint_silence_ms=700.0,
    llm_start="final",
    tts_commit="whole",
    barge_in_confirm_ms=float("inf"),
    state_policy=StatePolicy.SPOKEN_PREFIX,
)

DUPLEX_CONSERVATIVE = Policy(
    name="duplex-conservative",
    endpoint_silence_ms=700.0,
    llm_start="final",
    tts_commit="sentence",
    barge_in_confirm_ms=300.0,
    backchannel_max_ms=0.0,
    state_policy=StatePolicy.SPOKEN_PREFIX,
)

DUPLEX_FAST = Policy(
    name="duplex-fast",
    endpoint_silence_ms=250.0,
    llm_start="stable_partial",
    tts_commit="clause",
    barge_in_confirm_ms=120.0,
    backchannel_max_ms=0.0,
    state_policy=StatePolicy.SPOKEN_PREFIX,
)

# The load-bearing ablation: identical to DUPLEX_FAST in every timing-relevant
# field, so it produces the same latency and the same audio, and differs only in
# what it writes to history after an interruption.
DUPLEX_FAST_NAIVE_STATE = DUPLEX_FAST.with_(
    name="duplex-fast-naive-state",
    state_policy=StatePolicy.FULL_GENERATION,
)

ORACLE = Policy(
    name="oracle",
    endpoint_silence_ms=0.0,
    oracle_endpoint=True,
    llm_start="final",
    tts_commit="clause",
    barge_in_confirm_ms=0.0,
    state_policy=StatePolicy.SPOKEN_PREFIX,
)

ARMS = {
    p.name: p
    for p in (
        HALF_DUPLEX,
        DUPLEX_CONSERVATIVE,
        DUPLEX_FAST,
        DUPLEX_FAST_NAIVE_STATE,
        ORACLE,
    )
}

HEADLINE_ARMS = [
    "half-duplex",
    "duplex-conservative",
    "duplex-fast",
    "duplex-fast-naive-state",
]
"""`oracle` is excluded: it exists to make a null result interpretable, by
separating "our endpointer is bad" from "this target is unreachable"."""


__all__ = [
    "Policy",
    "ARMS",
    "HEADLINE_ARMS",
    "HALF_DUPLEX",
    "DUPLEX_CONSERVATIVE",
    "DUPLEX_FAST",
    "DUPLEX_FAST_NAIVE_STATE",
    "ORACLE",
]
