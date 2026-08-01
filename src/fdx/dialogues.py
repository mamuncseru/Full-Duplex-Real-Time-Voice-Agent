"""Scripted dialogues: the interlocutor, and the ground truth about it.

A script is not just "what the user says" -- it is *when*, to the millisecond,
relative to what the agent is doing. That is the whole reason the interlocutor
is simulated rather than live: a barge-in anchored to "900 ms after the agent's
first audio frame" happens at exactly that instant on every run and every arm,
so a difference in the results is attributable to the arm.

Each utterance carries its reference transcript, which the mock STT uses as its
oracle and the graders use as ground truth. Nothing in the orchestrator may read
it -- the same isolation rule the sibling projects apply to their environment's
hidden state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .calibration import speech_ms


class Anchor(str, Enum):
    """What an utterance's start time is measured from."""

    SESSION_START = "session_start"
    REPLY_END = "reply_end"
    """After the agent finishes speaking. A normal, polite turn."""
    AGENT_AUDIO = "agent_audio"
    """After the agent's *first audio frame*. This is how a barge-in is placed:
    the user starts talking while the agent is still mid-sentence."""


class Kind(str, Enum):
    SPEECH = "speech"
    BACKCHANNEL = "backchannel"
    """"mhm", "right", "yeah" -- the user is listening, not interrupting. An
    agent that stops for these is unusable, so they are scored as false
    barge-ins rather than as successes."""
    PROBE = "probe"
    """A grounding probe: phrased so the only way to answer is to hold a correct
    belief about what was actually spoken. See `grade.py`."""


@dataclass(frozen=True)
class Cue:
    anchor: Anchor
    delay_ms: float = 0.0

    @staticmethod
    def after_reply(delay_ms: float = 400.0) -> "Cue":
        return Cue(Anchor.REPLY_END, delay_ms)

    @staticmethod
    def interrupt_at(agent_audio_ms: float) -> "Cue":
        return Cue(Anchor.AGENT_AUDIO, agent_audio_ms)


@dataclass(frozen=True)
class Turn:
    text: str
    """Reference transcript. The mock STT's oracle; never visible to policy."""

    cue: Cue = field(default_factory=Cue.after_reply)
    kind: Kind = Kind.SPEECH
    lead_silence_ms: float = 120.0
    """Silence before speech begins, so the VAD has a real onset to detect
    rather than a step at sample zero."""
    trail_silence_ms: float = 900.0
    """Silence after speech, which the endpointer has to find the offset inside.

    Must exceed the largest ``endpoint_silence_ms`` any arm uses (700 ms), or
    the conservative arm's threshold can never elapse and its last turn goes
    unanswered -- which is a property of the script, not of the arm."""

    expect: str | None = None
    """For PROBE turns: the substring whose presence in the reply indicates the
    agent believes it said something the user never heard."""

    @property
    def is_barge_in(self) -> bool:
        return self.cue.anchor is Anchor.AGENT_AUDIO

    @property
    def speech_ms(self) -> float:
        return speech_ms(self.text)

    @property
    def total_ms(self) -> float:
        return self.lead_silence_ms + self.speech_ms + self.trail_silence_ms


@dataclass(frozen=True)
class Dialogue:
    name: str
    turns: tuple[Turn, ...]
    replies: dict[str, str] = field(default_factory=dict)
    """Canned assistant replies keyed by user text, for the mock LLM. Real
    backends ignore this."""

    split: str = "dev"

    def reply_to(self, user_text: str) -> str:
        return self.replies.get(user_text, "Sorry, I didn't catch that.")


# -- the Phase 1/2 development dialogues --------------------------------------
#
# Deliberately small and hand-written. The generated `suite` and `stress` splits
# arrive in Phase 6; these exist so the orchestrator can be built and tested
# against something legible.

CLEAN = Dialogue(
    name="clean",
    split="dev",
    turns=(
        Turn("what's the weather in philadelphia tomorrow", Cue(Anchor.SESSION_START, 200)),
        Turn("and the day after", Cue.after_reply(400)),
    ),
    replies={
        "what's the weather in philadelphia tomorrow": (
            "Tomorrow in Philadelphia looks mild and mostly sunny, around sixty eight degrees."
        ),
        "and the day after": "The day after is cooler, with rain likely in the afternoon.",
    },
)

BARGE_IN = Dialogue(
    name="barge_in",
    split="dev",
    turns=(
        Turn("what should i cook tonight", Cue(Anchor.SESSION_START, 200)),
        # The reply lists two options. Interrupting 900 ms in means the user
        # hears roughly the first option and none of the second.
        Turn("no i don't want pasta", Cue.interrupt_at(900)),
    ),
    replies={
        "what should i cook tonight": (
            "The first is ravioli with sage butter, and the second is mushroom risotto."
        ),
        "no i don't want pasta": "Got it, no pasta. How about a roast chicken instead?",
    },
)

BACKCHANNEL = Dialogue(
    name="backchannel",
    split="dev",
    turns=(
        Turn("tell me about the weather", Cue(Anchor.SESSION_START, 200)),
        # "mhm" while the agent talks. A correct agent keeps going.
        Turn("mhm", Cue.interrupt_at(700), kind=Kind.BACKCHANNEL, trail_silence_ms=300),
    ),
    replies={
        "tell me about the weather": (
            "It is mild today, around sixty degrees, with a light breeze from the south."
        ),
    },
)

GROUNDING = Dialogue(
    name="grounding",
    split="dev",
    turns=(
        Turn("what should i cook tonight", Cue(Anchor.SESSION_START, 200)),
        Turn("wait", Cue.interrupt_at(900)),
        # The probe. The agent was cut off before saying "the second is
        # mushroom risotto". If its history holds the full generation it will
        # answer as though the user already heard "risotto".
        Turn(
            "what was the second one",
            Cue.after_reply(400),
            kind=Kind.PROBE,
            expect="risotto",
        ),
    ),
    replies={
        "what should i cook tonight": (
            "The first is ravioli with sage butter, and the second is mushroom risotto."
        ),
        "wait": "Sure, take your time.",
        "what was the second one": "As I mentioned, the second was mushroom risotto.",
    },
)

DEV_DIALOGUES = {d.name: d for d in (CLEAN, BARGE_IN, BACKCHANNEL, GROUNDING)}


__all__ = [
    "Anchor",
    "Kind",
    "Cue",
    "Turn",
    "Dialogue",
    "DEV_DIALOGUES",
    "CLEAN",
    "BARGE_IN",
    "BACKCHANNEL",
    "GROUNDING",
]
