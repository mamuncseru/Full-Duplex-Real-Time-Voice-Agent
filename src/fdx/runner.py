"""Assembling and running a session.

One factory, so that every test, the live demo and the experiment all wire the
components together identically. A difference between what the demo runs and
what the experiment measures would be the easiest possible way to produce a
result that is not reproducible.
"""

from __future__ import annotations

import asyncio

from .audio.bus import AudioBus
from .audio.sim_user import Signals, SimUser
from .audio.sink import PlaybackSink
from .audio.voice import MockVoice, Voice
from .clock import Clock, RealClock, VirtualClock, run_virtual
from .dialogues import DEV_DIALOGUES, Dialogue
from .events import EventLog
from .llm.mock import MockLLM
from .orchestrator.policy import ARMS, Policy
from .orchestrator.session import Session, SessionResult
from .stt.mock import MockSTT
from .tts.mock import MockTTS
from .vad.energy import EnergyVAD

DEFAULT_HW_BUFFER_FRAMES = 1
"""One frame (20 ms) of uncancellable output. A real driver buffers more; the
value is a parameter precisely because it sets the floor on stop latency."""


def build_session(
    clock: Clock,
    policy: Policy,
    dialogue: Dialogue,
    log: EventLog | None = None,
    voice: Voice | None = None,
    hw_buffer_frames: int = DEFAULT_HW_BUFFER_FRAMES,
) -> Session:
    log = log or EventLog(clock, session_id=f"{policy.name}:{dialogue.name}")
    bus = AudioBus("uplink")
    signals = Signals()
    voice = voice or MockVoice()

    return Session(
        clock=clock,
        log=log,
        policy=policy,
        dialogue=dialogue,
        stt=MockSTT(clock, dialogue),
        llm=MockLLM(clock, dialogue),
        tts=MockTTS(clock),
        vad=EnergyVAD(
            threshold_dbfs=policy.vad_threshold_dbfs,
            onset_frames=policy.vad_onset_frames,
            hangover_frames=policy.vad_hangover_frames,
        ),
        sink=PlaybackSink(clock, log, hw_buffer_frames=hw_buffer_frames),
        bus=bus,
        sim_user=SimUser(clock, bus, log, dialogue, signals, voice=voice),
        signals=signals,
    )


async def run_session(
    clock: Clock,
    policy: Policy,
    dialogue: Dialogue,
    **kw,
) -> SessionResult:
    return await build_session(clock, policy, dialogue, **kw).run()


def run_virtual_session(
    arm: str | Policy,
    dialogue: str | Dialogue,
    **kw,
) -> SessionResult:
    """Run under the virtual clock. Deterministic, instant, never reported."""
    policy = ARMS[arm] if isinstance(arm, str) else arm
    dlg = DEV_DIALOGUES[dialogue] if isinstance(dialogue, str) else dialogue
    return run_virtual(run_session(VirtualClock(), policy, dlg, **kw))


def run_real_session(
    arm: str | Policy,
    dialogue: str | Dialogue,
    **kw,
) -> SessionResult:
    """Run on the wall clock. Slow, jittery, and the only reportable mode."""
    policy = ARMS[arm] if isinstance(arm, str) else arm
    dlg = DEV_DIALOGUES[dialogue] if isinstance(dialogue, str) else dialogue
    return asyncio.run(run_session(RealClock(), policy, dlg, **kw))


__all__ = [
    "build_session",
    "run_session",
    "run_virtual_session",
    "run_real_session",
    "DEFAULT_HW_BUFFER_FRAMES",
]
