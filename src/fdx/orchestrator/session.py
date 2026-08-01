"""The full-duplex session loop.

Four things run concurrently and only one of them may ever block:

* the **interlocutor**, publishing microphone frames on the wall clock;
* the **STT worker**, on its own bus subscription, so a 23 ms decode cannot
  delay the detector's view of the same audio;
* the **sink**, draining audio at frame rate;
* the **mic loop** here, which runs VAD and endpointing and must stay free --
  every millisecond it spends is charged straight to barge-in latency.

Generation and synthesis therefore happen in a *separate task*, not inline. That
is not a stylistic choice: if `_respond` ran on the mic loop, the agent would be
deaf for the entire duration of its own reply, which is the definition of
half-duplex. Barge-in is implemented by cancelling that task and flushing the
sink, and the ordering matters -- the sink is flushed first, because it is what
the user can hear.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from ..audio.bus import AudioBus, Subscriber
from ..audio.frame import Frame
from ..audio.sim_user import SimUser, Signals
from ..audio.sink import FlushPoint, PlaybackSink
from ..clock import Clock
from ..dialogues import Dialogue
from ..events import Ev, EventLog
from ..llm.base import GenerationStats, StreamingLLM
from ..state import ConversationState
from ..stt.base import Hypothesis, StreamingSTT
from ..tts.base import StreamingTTS, SynthesisStats, split_clauses
from ..vad.base import VAD, VadState
from .policy import Policy

SYSTEM_PROMPT = (
    "You are a voice assistant. Reply in one or two short spoken sentences."
)


class State:
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


@dataclass
class TurnRecord:
    index: int
    user_text: str = ""
    generated: str = ""
    spoken_chars: int = 0
    interrupted: bool = False
    tokens: int = 0
    tts_frames: int = 0
    flush: FlushPoint | None = None


@dataclass
class SessionResult:
    log: EventLog
    state: ConversationState
    turns: list[TurnRecord] = field(default_factory=list)
    sink_stats: dict = field(default_factory=dict)
    bus_stats: dict = field(default_factory=dict)
    policy_name: str = ""
    dialogue_name: str = ""
    is_mock: bool = True


class SttWorker:
    """Owns the recogniser and keeps its decodes off the audio path.

    The lock serialises partial and final decodes against each other, which is
    real: one recogniser cannot run two passes at once. Without it, an endpoint
    arriving mid-partial would produce two concurrent decodes and a final
    hypothesis that raced its own partial.
    """

    def __init__(self, log: EventLog, stt: StreamingSTT, sub: Subscriber):
        self.log = log
        self.stt = stt
        self.sub = sub
        self.latest: Hypothesis | None = None
        self._lock = asyncio.Lock()
        self._finalizing = False

    async def run(self) -> None:
        async for frame in self.sub.frames():
            self.stt.feed(frame)
            if self._finalizing or not self.stt.due_for_partial:
                continue
            async with self._lock:
                hyp = await self.stt.partial()
            if hyp and hyp.text:
                self.latest = hyp
                self.log.emit(
                    Ev.ASR_PARTIAL,
                    source="stt",
                    text=hyp.text,
                    stable_chars=hyp.stable_chars,
                    audio_ms=hyp.audio_ms,
                )

    async def finalize(self) -> Hypothesis:
        self._finalizing = True
        try:
            async with self._lock:
                hyp = await self.stt.final()
        finally:
            self._finalizing = False
        self.latest = None
        self.log.emit(Ev.ASR_FINAL, source="stt", text=hyp.text, audio_ms=hyp.audio_ms)
        return hyp


class Session:
    def __init__(
        self,
        clock: Clock,
        log: EventLog,
        policy: Policy,
        dialogue: Dialogue,
        stt: StreamingSTT,
        llm: StreamingLLM,
        tts: StreamingTTS,
        vad: VAD,
        sink: PlaybackSink,
        bus: AudioBus,
        sim_user: SimUser,
        signals: Signals,
    ):
        self.clock = clock
        self.log = log
        self.policy = policy
        self.dialogue = dialogue
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.vad = vad
        self.sink = sink
        self.bus = bus
        self.sim_user = sim_user
        self.signals = signals

        self.state = ConversationState(policy=policy.state_policy)
        self.turns: list[TurnRecord] = []

        self._mode = State.LISTENING
        self._turn = 0
        self._respond_task: asyncio.Task | None = None
        self._gen: GenerationStats | None = None
        self._syn: SynthesisStats | None = None
        self._record: TurnRecord | None = None
        self._heard_speech = False
        self._barged = False
        self._await_fresh_speech = False
        self._utterances_seen = 0

    # -- lifecycle ------------------------------------------------------------

    async def run(self) -> SessionResult:
        """Warm up, then run until the script is exhausted."""
        await self._warmup()

        mic = self.bus.subscribe("orchestrator")
        worker = SttWorker(self.log, self.stt, self.bus.subscribe("stt"))

        self.log.emit(
            Ev.SESSION_START,
            source="session",
            policy=self.policy.name,
            dialogue=self.dialogue.name,
            clock=self.clock.kind,
        )

        tasks = [
            asyncio.create_task(self.sim_user.run(), name="sim_user"),
            asyncio.create_task(worker.run(), name="stt_worker"),
            self.sink.start(),
        ]
        self._worker = worker

        try:
            async for frame in mic.frames():
                await self._on_frame(frame)
                if self._should_finish():
                    break
            # Let any reply still in flight finish speaking.
            await self._settle()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.bus.close()
            self.log.emit(Ev.SESSION_END, source="session")

        return SessionResult(
            log=self.log,
            state=self.state,
            turns=self.turns,
            sink_stats=self.sink.stats.summary(),
            bus_stats=self.bus.stats,
            policy_name=self.policy.name,
            dialogue_name=self.dialogue.name,
            is_mock=self.stt.is_mock and self.llm.is_mock and self.tts.is_mock,
        )

    async def _warmup(self) -> None:
        """Pay all three cold starts before any audio is accepted.

        Phase 0f: 1311 ms summed. Skipping this does not save time, it moves
        the cost onto the user's first turn and triples its latency.
        """
        await asyncio.gather(self.stt.warmup(), self.llm.warmup(), self.tts.warmup())

    def _should_finish(self) -> bool:
        """The script is exhausted and nothing is left in flight.

        The microphone never stops on its own, so termination is decided here.
        All four conditions are needed: the last utterance must have been
        spoken, its endpoint must have fired, and its reply must have finished.
        """
        return (
            self.sim_user.done
            and self._mode == State.LISTENING
            and not self._heard_speech
            and (self._respond_task is None or self._respond_task.done())
        )

    async def _settle(self) -> None:
        if self._respond_task and not self._respond_task.done():
            try:
                await asyncio.wait_for(self._respond_task, timeout=30.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass

    # -- the mic loop ---------------------------------------------------------

    async def _on_frame(self, frame: Frame) -> None:
        vad = self.vad.push(frame)

        if self._mode == State.LISTENING:
            self._listen(vad)
        elif self.policy.full_duplex:
            # Listening while speaking is the whole point; half-duplex skips
            # this branch and is deaf until its reply finishes.
            self._maybe_barge_in(vad)

    def _listen(self, vad: VadState) -> None:
        if self.policy.oracle_endpoint:
            # Checked *before* the is_speech guard. The VAD stays active through
            # its hangover window, so routing the oracle through the normal path
            # would charge it 120 ms it is defined not to pay -- and a ceiling
            # arm that inherits the detector's floor is not a ceiling.
            if vad.is_speech:
                self._heard_speech = True
            if self._heard_speech and self._oracle_offset_reached():
                self._fire_endpoint(vad)
            return

        if vad.is_speech:
            self._heard_speech = True
            return
        if not self._heard_speech:
            return
        if vad.silence_ms < self.policy.endpoint_silence_ms:
            return
        self._fire_endpoint(vad)

    def _fire_endpoint(self, vad: VadState) -> None:
        self._heard_speech = False
        self._await_fresh_speech = True
        # The turn begins at the endpoint decision, not at TURN_START. Both the
        # endpoint and the final ASR *cause* this turn, so they have to carry
        # its number -- filing them under the previous turn made `metrics` pair
        # a turn's audio with the next turn's ASR and report negative latency.
        self._turn += 1
        self.log.set_turn(self._turn)
        self.log.emit(
            Ev.ENDPOINT_DECIDED,
            source="endpointer",
            silence_ms=vad.silence_ms,
            threshold_ms=self.policy.endpoint_silence_ms,
            oracle=self.policy.oracle_endpoint,
        )
        self._mode = State.THINKING
        self._respond_task = asyncio.create_task(self._respond(), name="respond")

    def _oracle_offset_reached(self) -> bool:
        """Ceiling arm only: the script knows exactly when the user stopped."""
        if len(self.sim_user.spoken) > self._utterances_seen:
            self._utterances_seen = len(self.sim_user.spoken)
            return True
        return False

    def _maybe_barge_in(self, vad: VadState) -> None:
        if self._await_fresh_speech:
            # The endpoint fires while the VAD is still inside its hangover
            # window, so `is_speech` is *still true* -- carrying a speech run
            # hundreds of milliseconds long -- for the user's turn that just
            # ended. Without this gate the agent interrupts itself with the tail
            # of the utterance it is replying to, instantly, before it has said
            # a word. Any speech run already in progress is disqualified; only a
            # run that starts after the reply does can be a barge-in.
            if not vad.is_speech:
                self._await_fresh_speech = False
            return
        if self._barged or not vad.is_speech:
            return
        if vad.speech_ms < self.policy.barge_in_confirm_ms:
            return
        if 0 < self.policy.backchannel_max_ms:
            # Phase 5 replaces this with a real classifier. Until then the
            # backchannel knob is off in every arm, so every "mhm" interrupts --
            # a false-barge-in rate that the metrics are expected to expose.
            pass
        self._barged = True
        self._interrupt(vad)

    # -- responding -----------------------------------------------------------

    async def _respond(self) -> None:
        # The whole body is guarded, including the ASR wait. A barge-in landing
        # during finalize() cancels this task before it reaches the inner try,
        # and if `agent_reply_end` is not signalled on that path the scripted
        # interlocutor waits on it forever and the session deadlocks.
        try:
            await self._respond_inner()
        finally:
            self._mode = State.LISTENING
            self.signals.agent_reply_end.set()

    async def _respond_inner(self) -> None:
        hyp = await self._worker.finalize()
        user_text = hyp.text.strip()
        if not user_text:
            return

        self.log.emit(Ev.TURN_START, source="session", user_text=user_text)

        self.state.add_user(user_text)
        record = TurnRecord(index=self._turn, user_text=user_text)
        self._record = record
        self.turns.append(record)

        gen = GenerationStats()
        syn = SynthesisStats()
        self._gen, self._syn = gen, syn
        self._barged = False

        self.sink.open_stream()
        watcher = asyncio.create_task(self._announce_first_audio(), name="first_audio")

        try:
            self._mode = State.SPEAKING
            self.log.emit(Ev.LLM_START, source="llm")
            await self._generate_and_speak(gen, syn)

            self.sink.end_stream()
            await self.sink.wait_drained()

            record.generated = gen.text
            record.spoken_chars = len(gen.text)
            record.tokens = gen.tokens
            record.tts_frames = syn.frames
            self.state.add_assistant(gen.text, len(gen.text), interrupted=False)
            self.log.emit(
                Ev.STATE_COMMITTED,
                source="state",
                interrupted=False,
                spoken_chars=len(gen.text),
                policy=self.policy.state_policy.value,
            )
        except asyncio.CancelledError:
            # Barge-in. The flush and the state commit already happened
            # synchronously in _interrupt(); nothing async may run here, because
            # this task is being torn down.
            gen.cancelled = True
            syn.cancelled = True
            raise
        finally:
            watcher.cancel()
            self.log.emit(Ev.TURN_END, source="session")

    async def _generate_and_speak(
        self, gen: GenerationStats, syn: SynthesisStats
    ) -> None:
        pending = ""
        char_pos = 0
        first_token = True

        async for piece in self.llm.stream(
            self.state.messages(SYSTEM_PROMPT), gen
        ):
            if first_token:
                self.log.emit(Ev.LLM_FIRST_TOKEN, source="llm", piece=piece)
                first_token = False
            pending += piece
            ready, pending = split_clauses(pending, self.policy.tts_commit)
            for clause in ready:
                char_pos = await self._speak(clause, char_pos, syn)

        self.log.emit(Ev.LLM_DONE, source="llm", tokens=gen.tokens)
        if pending.strip():
            await self._speak(pending, char_pos, syn)

    async def _speak(self, text: str, char_offset: int, syn: SynthesisStats) -> int:
        if not text:
            return char_offset
        first = syn.frames == 0
        if first:
            self.log.emit(Ev.TTS_START, source="tts", text=text)
        async for frame in self.tts.synthesize(text, char_offset, syn):
            if first:
                self.log.emit(Ev.TTS_FIRST_FRAME, source="tts", char_start=frame.char_start)
                first = False
            self.sink.enqueue(frame)
        return char_offset + len(text)

    async def _announce_first_audio(self) -> None:
        """Anchor the interlocutor's barge-in cue on *playback*, not synthesis.

        Synthesis runs ~20x faster than real time, so anchoring on TTS output
        would place a "900 ms into the reply" interruption before the user had
        heard anything at all.
        """
        await self.sink.first_frame.wait()
        self.signals.agent_first_audio.set()

    # -- interruption ---------------------------------------------------------

    def _interrupt(self, vad: VadState) -> None:
        """Stop speaking. Synchronous, because every await here is latency.

        Order is deliberate: flush the sink before cancelling generation. The
        sink is what the user hears, and cancelling first would leave audio
        playing for however long the cancellation takes to propagate.
        """
        self.log.emit(
            Ev.BARGE_IN_DETECTED,
            source="vad",
            speech_ms=vad.speech_ms,
            confirm_ms=self.policy.barge_in_confirm_ms,
        )
        point = self.sink.flush()
        self.log.emit(Ev.CANCEL_ISSUED, source="session")

        if self._respond_task and not self._respond_task.done():
            self._respond_task.cancel()

        gen = self._gen
        record = self._record
        if gen is not None:
            spoken = point.spoken_char_end or 0
            entry = self.state.add_assistant(gen.text, spoken, interrupted=True)
            self.log.emit(
                Ev.STATE_COMMITTED,
                source="state",
                interrupted=True,
                generated_chars=len(gen.text),
                spoken_chars=spoken,
                committed_chars=len(entry.text),
                divergence=entry.divergence,
                policy=self.policy.state_policy.value,
            )
            if record is not None:
                record.generated = gen.text
                record.spoken_chars = spoken
                record.interrupted = True
                record.tokens = gen.tokens
                record.tts_frames = self._syn.frames if self._syn else 0
                record.flush = point

        self._mode = State.LISTENING
        self._heard_speech = True  # the barge-in speech is the next user turn


__all__ = ["Session", "SessionResult", "SttWorker", "TurnRecord", "State", "SYSTEM_PROMPT"]
