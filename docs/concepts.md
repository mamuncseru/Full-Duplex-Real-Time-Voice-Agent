# Concepts

## The claim under test

Sub-second full-duplex voice demos are everywhere. Almost all of them report
one number — time to first audio — and omit what happens to conversation state
when the user interrupts mid-sentence.

> **Every technique that buys latency also increases the amount of speech the
> agent believes it delivered but did not. Does that cost appear anywhere in
> the numbers people report — and what is the actual exchange rate?**

Cutting time-to-first-audio means committing earlier: shorter endpoint silence,
starting the LLM on a partial transcript, and pushing TTS audio out clause by
clause. When a barge-in arrives, the LLM has already generated ahead and TTS
has already synthesised seconds of audio that the user will never hear. If
conversation history records the generated string rather than what the playback
sink emitted, the agent's context diverges from the user's memory — a
correctness failure that is invisible to every latency metric.

---

## The four contracts

A latency result is only as honest as its clock, and an interruption result is
only as honest as its ground truth. All four contracts are enforced in code and
pinned by tests.

### 1. The spoken-prefix contract

When a turn is interrupted, the assistant message written to
`ConversationState` must be the transcript prefix corresponding to **audio
frames the playback sink actually emitted**, truncated at the flush boundary —
never the full generated text, and never dropped.

This requires plumbing character offsets end to end:

1. `StreamingTTS.synthesize(text, char_offset, stats)` tags every 20 ms `Frame`
   with `(char_start, char_end)` indexing into the full reply.
2. `PlaybackSink.flush()` discards pending frames, keeps frames already
   committed to the hardware DAC buffer (`hw_buffer_frames`), and returns a
   `FlushPoint` whose `spoken_char_end` looks ahead to the last **committed**
   frame — because frames in the DAC cannot be recalled and *will* be heard.
3. `ConversationState.add_assistant(generated, spoken_char_end, interrupted)`
   slices `generated[:spoken_char_end]` under `StatePolicy.SPOKEN_PREFIX`.

`StatePolicy.FULL_GENERATION` exists solely for the `duplex-fast-naive-state`
ablation so the cost of omitting this plumbing can be measured in isolation.

### 2. The single-clock contract

No component reports its own latency. Every stage only appends typed records
(`Ev.USER_SPEECH_OFFSET`, `Ev.ENDPOINT_DECIDED`, `Ev.ASR_FINAL`,
`Ev.LLM_FIRST_TOKEN`, `Ev.TTS_FIRST_FRAME`, `Ev.SINK_FIRST_FRAME`,
`Ev.BARGE_IN_DETECTED`, `Ev.SINK_FLUSHED`, …) into one `EventLog` stamped from
one monotonic `Clock`.

`fdx.metrics.compute()` is the only place durations are computed. A component
cannot exclude its own queueing delay because it never sees the other end of
the interval.

### 3. The real-time contract

The audio bus and playback sink run at wall-clock pace (20 ms frames, 16 kHz
mono int16, 320 samples per frame). `Deadlines.tick()` schedules against
absolute grid instants \(t_0 + n \cdot 0.02\text{ s}\) rather than sleeping
20 ms between frames:

- A late frame is recorded late; missed grid instants are abandoned and counted
  as skips rather than fired in a catch-up burst.
- Mid-utterance starvation at the sink emits `Ev.SINK_UNDERRUN` and increments
  `SinkStats.underruns`, guarding against pipelines that hit a latency target
  while producing choppy audio.

### 4. The ground-truth contract

The interlocutor (`SimUser`) is scripted rather than a live microphone. Each
utterance carries exact speech onset and offset timestamps (`USER_SPEECH_ONSET`,
`USER_SPEECH_OFFSET`) and a `Cue` anchored to `SESSION_START`, `REPLY_END`, or
`AGENT_AUDIO` (for example, `Cue.interrupt_at(900)` fires 900 ms after the
agent's first audible frame).

Why not a live microphone?

- **Exact ground truth.** Barge-in stop latency is
  \(t_{\text{last agent frame}} - t_{\text{true user onset}}\). With a human,
  the second term is unknowable to within hundreds of milliseconds — the same
  order as the quantity being measured.
- **Reproducibility.** Every arm sees byte-identical timing, so differences are
  attributable to the policy, not to a human barging in 80 ms later.
- **Adversarial timing.** Stress tests can land barge-ins on exact TTS chunk
  boundaries or inside the endpointer's confirmation window.

The honest cost is that there is no acoustic echo path; real-microphone
barge-in is strictly harder than what is measured here.

---

## Architecture of the duplex loop

Four async tasks run concurrently inside `Session` (`src/fdx/orchestrator/session.py`),
and only the mic loop is on the barge-in critical path:

```mermaid
flowchart TB
  SU["SimUser<br/>20 ms PCM frames"] -->|uplink| BUS["AudioBus"]
  BUS -->|sub 1| MIC["Mic loop<br/>EnergyVAD + Endpointer + Barge-in"]
  BUS -->|sub 2| STT["SttWorker<br/>partial & final decodes"]
  MIC -->|spawn / cancel| RESP["_respond task<br/>StreamingLLM → clause split → StreamingTTS"]
  STT -->|Hypothesis| RESP
  RESP -->|char-tagged Frames| SINK["PlaybackSink<br/>pending queue → DAC hw buffer"]
  MIC -.->|1. flush first<br/>2. cancel task| SINK
  SINK -->|FlushPoint.spoken_char_end| STATE["ConversationState"]
```

- **Cancellation order matters.** On barge-in, the mic loop flushes the sink
  *before* cancelling `_respond`, because the sink is what the user can hear.
- **Self-interruption guard.** When an endpoint fires, the VAD is still inside
  its hangover window (`is_speech=True`). Barge-in therefore requires a speech
  run that *began* after the reply started, preventing the agent from
  interrupting itself on the user's previous utterance.

---

## The five arms

Every arm is a frozen `Policy` dataclass in `src/fdx/orchestrator/policy.py`,
running through the exact same `Session` code path:

| Arm | `full_duplex` | `endpoint_silence_ms` | `llm_start` | `tts_commit` | `barge_in_confirm_ms` | `state_policy` |
| --- | --- | --- | --- | --- | --- | --- |
| `half-duplex` | `False` | 700 ms | `final` | `whole` | ∞ | `spoken_prefix` |
| `duplex-conservative` | `True` | 700 ms | `final` | `sentence` | 300 ms | `spoken_prefix` |
| `duplex-fast` | `True` | 250 ms | `stable_partial` | `clause` | 120 ms | `spoken_prefix` |
| `duplex-fast-naive-state` | `True` | 250 ms | `stable_partial` | `clause` | 120 ms | **`full_generation`** |
| `oracle`* | `True` | 0 ms (ground truth) | `final` | `clause` | 0 ms | `spoken_prefix` |

`oracle` is excluded from `HEADLINE_ARMS`. It exists so a flat result can be
attributed — separating "our endpointer is bad" from "the latency target is
unreachable with these components".

---

## VirtualClock vs. RealClock

`fdx.clock` provides two implementations behind one `Clock` interface:

- **`RealClock`** reads wall-clock monotonic time (`loop.time()` / `time.monotonic()`).
  It is the **only** clock whose logs may produce a reportable latency number
  (`SessionMetrics.reportable` requires `clock.is_real and not is_mock`).
- **`VirtualClock`** runs inside `_VirtualLoop`, an `asyncio.SelectorEventLoop`
  subclass that advances `_vtime` directly to the next scheduled timer whenever
  no callbacks are ready. A 40-second dialogue executes in milliseconds with
  zero test-mode branches in the orchestrator.

---

## Grounding probes and state divergence

A grounding probe is a user turn placed after an interruption whose answer
depends on knowing what was actually spoken aloud. For example, in `GROUNDING`
(`src/fdx/dialogues.py`), the agent is interrupted 900 ms into *"The first is
ravioli with sage butter, and the second is mushroom risotto."* — having spoken
only 25 characters (*"The first is ravioli with"*). The user then asks *"what
was the second one"*.

- Currently (Phases 1–3, mock LLM), failure is measured **structurally** via
  `divergence_chars` — characters stored in `ConversationState` that were never
  emitted by the sink.
- In Phase 6 (real LLM), `grade.py` will additionally grade **behaviourally**
  whether the model presupposes unheard text (*"As I mentioned, ..."*) vs.
  introducing it as new information.
