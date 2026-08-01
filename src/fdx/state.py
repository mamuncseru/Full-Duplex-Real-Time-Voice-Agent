"""Conversation state — where contract #1 is decided, in one branch.

When a turn completes normally, what the agent generated and what the user heard
are the same string and none of this matters. When the turn is interrupted they
diverge, and the system has to choose what to write down. Three choices appear in
real implementations:

``SPOKEN_PREFIX``
    The generated text truncated at the audio the sink actually emitted. Correct,
    and the only option that requires the flush point to be plumbed all the way
    back from playback to a character offset.

``FULL_GENERATION``
    Everything the model produced. This is the *default* in most implementations,
    not because anyone chose it, but because the full string is the thing lying
    around when the cancel arrives. Every later turn is then grounded on
    sentences the user never heard.

``DROP``
    Nothing. Avoids the false-belief failure and creates a different one: the
    user heard something and will refer to it, and the agent has no record.

The choice costs one line and no latency, which is precisely why it is worth
measuring -- nothing in a latency benchmark can see it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .llm.base import Message


class StatePolicy(str, Enum):
    SPOKEN_PREFIX = "spoken_prefix"
    FULL_GENERATION = "full_generation"
    DROP = "drop"


@dataclass
class Entry:
    role: str
    text: str
    """What goes into the LLM's context -- the agent's belief."""

    generated: str = ""
    """Everything produced, whether or not it was heard."""

    spoken_chars: int = 0
    """Characters that actually reached the user."""

    interrupted: bool = False

    @property
    def divergence(self) -> int:
        """Characters the agent believes it said that were never emitted.

        The direct measurement of the failure the grounding probes detect
        behaviourally. Zero for every uninterrupted turn, and for every
        interrupted turn under ``SPOKEN_PREFIX``.
        """
        return max(0, len(self.text) - self.spoken_chars) if self.role == "assistant" else 0

    @property
    def unspoken(self) -> str:
        return self.generated[self.spoken_chars :]


@dataclass
class ConversationState:
    policy: StatePolicy = StatePolicy.SPOKEN_PREFIX
    entries: list[Entry] = field(default_factory=list)

    def add_user(self, text: str) -> Entry:
        entry = Entry(role="user", text=text, generated=text, spoken_chars=len(text))
        self.entries.append(entry)
        return entry

    def add_assistant(
        self, generated: str, spoken_char_end: int | None, interrupted: bool
    ) -> Entry:
        spoken = len(generated) if not interrupted else max(0, spoken_char_end or 0)
        spoken = min(spoken, len(generated))

        if not interrupted or self.policy is StatePolicy.SPOKEN_PREFIX:
            text = generated[:spoken]
        elif self.policy is StatePolicy.FULL_GENERATION:
            text = generated
        else:  # DROP
            text = ""

        entry = Entry(
            role="assistant",
            text=text,
            generated=generated,
            spoken_chars=spoken,
            interrupted=interrupted,
        )
        if text or not interrupted:
            self.entries.append(entry)
        return entry

    # -- views ----------------------------------------------------------------

    def messages(self, system: str | None = None) -> list[Message]:
        out = [Message("system", system)] if system else []
        out.extend(Message(e.role, e.text) for e in self.entries if e.text)
        return out

    @property
    def divergence_chars(self) -> int:
        return sum(e.divergence for e in self.entries)

    @property
    def interrupted_turns(self) -> int:
        return sum(1 for e in self.entries if e.interrupted)

    def transcript(self) -> str:
        return "\n".join(
            f"{e.role}: {e.text}" + (" [interrupted]" if e.interrupted else "")
            for e in self.entries
        )


__all__ = ["ConversationState", "Entry", "StatePolicy"]
