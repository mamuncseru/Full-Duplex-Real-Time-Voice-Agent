# Roadmap — Full-Duplex Real-Time Voice Agent

Living plan. Updated as phases land.

**Goal.** Build a voice agent that listens and speaks *at the same time*: streaming
speech-to-text, streaming LLM reasoning, streaming text-to-speech, with **barge-in**
(the user starts talking, generation and audio stop mid-sentence), conversation
state that survives the interruption, and **sub-second** time-to-first-audio.
Instrument every stage against one clock and display per-turn latency live.

That is the engineering deliverable. It is also, stated that way, a demo — and
demos of this exact system are everywhere. The research content is in what the
demos do not measure:

> **Every technique that buys latency also increases the amount of speech the
> agent believes it delivered but did not. Does that cost appear anywhere in the
> numbers people report — and what is the actual exchange rate?**

Cutting time-to-first-audio means committing earlier and more often: endpointing
before the user is really finished, starting the LLM on an ASR hypothesis that may
still change, and pushing TTS audio out a clause at a time instead of a sentence at
a time. Each of those is a bet. Each bet that loses gets thrown away on barge-in.
And the discarded work is not free, because the *conversation history* is written
from what the model generated, while the *user's* history is written from what
their ears received. Those two diverge exactly at an interruption, and from then
on the agent is grounded on a sentence nobody heard.

This project measures both axes on the same runs, against ground truth, and reports
the frontier rather than a single number.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| Concurrency | `asyncio`, one event loop; every model call in a thread executor | Full-duplex *is* a concurrency problem. Cancellation has to be a first-class primitive, and `asyncio.CancelledError` already is one |
| Interlocutor | **Scripted simulated user** on a real-time audio bus, not a live microphone | This host has no PCM device (`/dev/snd` is empty) — but that is the lesser reason. See "Why not a live microphone" |
| Clock | `RealClock` for every reported number; `VirtualClock` for tests, and it may never produce a reported number | A virtual clock measures algorithmic latency. Only a real one measures deliverable latency |
| Accounting | One `EventLog`, monotonic ns, single writer per event type | No component may report its own latency. Same reasoning as the sibling projects' `CallLedger` |
| Backends | Mock-first (deterministic, calibrated latency profiles) with real backends behind the identical interface | Tests and CI must run with no GPU, no network, and no audio device. Calibration is now fixed to the Phase 0f measurements: STT final 23 ms, LLM first token 66 ms / 21 ms per token, TTS first chunk 122 ms |
| Sweep axis | The **endpoint threshold**, not model size | Phase 0f: the endpoint wait is 54% of the latency budget and the three models together are 46%. Swapping models cannot move the headline; the policy can |
| Real STT | `faster-whisper` `base.en`, chunked streaming w/ partial hypotheses | Small enough to hold a real-time factor well under 1 on one A40, and it emits stable partials |
| Real LLM | `Qwen2.5-1.5B-Instruct`, already in the local HF cache | Time-to-first-token dominates here, not quality. 0.5B and 7B are the ablation rungs |
| Real TTS | Piper (ONNX, CPU), synthesised per clause | Streams from the first clause, runs on CPU so it does not contend with STT/LLM for the GPU |
| Audio format | 16 kHz mono int16, 20 ms frames (320 samples) | The frame is the unit of every latency measurement in the system, and 20 ms is the standard VAD frame |
| Compute | Slurm `gpu` partition, `nedc_012` (4× A40 48GB) | Same cluster as the sibling projects |

## The four contracts

A latency result is only as honest as its clock, and an interruption result is only
as honest as its ground truth. All four are enforced in code.

### 1. The spoken-prefix contract — history records what was *heard*, not what was generated

When a turn is interrupted, the assistant message written to conversation state is
the transcript prefix corresponding to **audio frames the sink actually emitted**,
truncated at the frame boundary where playback was flushed — never the full
generated text, and never nothing.

This requires the playback sink to report its flush point back up through TTS to the
token stream, so every synthesised frame carries the character span that produced it.
Most architectures do not plumb that, which is why the default failure is to write
the full generation. The `duplex-fast-naive-state` arm exists to measure exactly what
that default costs.

### 2. The single-clock contract — no component reports its own latency

Every stage emits typed events (`user_speech_onset`, `endpoint_decided`,
`asr_final`, `llm_first_token`, `tts_first_frame`, `sink_first_frame`,
`cancel_issued`, `sink_last_frame`, …) into one `EventLog` stamped from one
monotonic clock. All metrics are *derived* from that log after the run. No stage
computes a duration about itself, and no stage can quietly exclude its own queueing
delay — which is the usual way published first-token numbers are wrong.

### 3. The real-time contract — a late frame is recorded late, never caught up

The audio bus runs at wall-clock pace. If the loop is stalled and a 20 ms frame is
delivered 35 ms after its deadline, the log records 35 ms; the bus does not "catch
up" by dispatching a burst. Under-runs at the sink are counted as a first-class
metric, because a pipeline that hits its latency target while producing choppy audio
has not hit anything.

### 4. The ground-truth contract — the script knows when the user started talking

Because the interlocutor is scripted, the exact sample at which barge-in speech
begins is known. Detection latency, false-trigger rate and missed-barge-in rate are
therefore *exact*, not estimated. This is measurement that a live-microphone setup
cannot produce at all, and it is the reason the simulator is the primary instrument
rather than a fallback.

## Why not a live microphone

Beyond this host having no audio device:

- **Ground truth.** Barge-in latency is `first agent frame silenced − true onset of
  user speech`. With a human, the second term is unknowable to within a few hundred
  milliseconds — which is the same order as the quantity being measured.
- **Reproducibility.** A regression in stop latency has to be attributable to the
  change, not to the human having barged in 80 ms later that time.
- **Adversarial timing is unreachable otherwise.** The interesting barge-ins are the
  ones that land exactly on a TTS chunk boundary, exactly between the endpointer's
  two confirmation frames, or 40 ms before the first audio frame of a reply. No
  human can be asked to do that on cue; the script does it every run.

The honest cost is stated in "Known limitations": no acoustic echo, so acoustic echo
cancellation is out of scope, and real-microphone barge-in is strictly harder than
what is measured here.

## The environment: a scripted interlocutor on a real-time bus

A dialogue script is a list of user utterances with **timing directives** attached,
played out through the same 20 ms frame bus the real microphone path would use:

```yaml
- say: "what's the weather in philadelphia tomorrow"
  then: wait_for_reply
- barge_in:
    at: {after_agent_audio_ms: 900}     # 900 ms into the agent's reply
    say: "no, the day after"
- say: "mhm"                            # backchannel — must NOT interrupt
  at: {after_agent_audio_ms: 400}
- probe: "what was the second one you mentioned"   # grounding probe
```

Utterance audio comes from pre-rendered fixtures so the STT input is byte-identical
across arms and runs. The script carries, per utterance, the ground-truth sample
index of speech onset and offset, the reference transcript, and — for `probe` turns —
an exact grader.

### Grounding probes: the headline correctness measurement

A grounding probe is a user turn placed immediately after an interruption, phrased so
that the *only* way to answer it is to have a correct belief about what was actually
spoken. The agent is interrupted while listing options, having said "the first is X"
aloud and generated "the second is Y" but never emitted it. The probe asks about the
second one.

- An agent whose history holds the **spoken prefix** has no Y in context. The correct
  behaviour is to offer Y as new information (or ask for clarification) — it must not
  presuppose Y was already said.
- An agent whose history holds the **full generation** believes it already said Y and
  refers back to it: *"as I mentioned, Y"*. The user never heard Y. That is the
  failure, and it is graded by exact pattern match on back-reference, not by an LLM
  judge.

Probes are constructed so that both arms have identical latency and identical audio,
and differ only in the contents of one string. That isolation is the whole point: it
demonstrates a correctness failure that is *perfectly invisible* to every latency
metric in the system.

## The arms

| Arm | Endpointing | LLM starts | TTS commits | Barge-in | State on interrupt |
| --- | --- | --- | --- | --- | --- |
| `half-duplex` | 700 ms silence | after final ASR | whole reply | **deaf while speaking** | n/a |
| `duplex-conservative` | 700 ms silence | after final ASR | per sentence | VAD + 300 ms confirm | spoken prefix |
| `duplex-fast` | 250 ms silence + semantic completeness | on stable partial | per clause | VAD + 120 ms confirm | spoken prefix |
| `duplex-fast-naive-state` | *identical to `duplex-fast`* | *identical* | *identical* | *identical* | **full generated text** |
| `oracle` | ground-truth offset from script | ground truth | per clause | ground-truth onset | spoken prefix |

`half-duplex` is the floor and the thing most "voice agent" tutorials actually build.
`duplex-fast-naive-state` differs from `duplex-fast` in one line of code and is the
experiment's load-bearing ablation. `oracle` is excluded from headline numbers; it
exists so that a flat result can be attributed — it separates "our endpointer is bad"
from "this latency target is unreachable with these components", two failures that
look identical in a single mean.

## What gets measured

Latency is the headline, but a latency number with no correctness number attached is
the thing this project exists to argue against. Everything below is derived from the
`EventLog` after the run.

| Metric | Why it is here |
| --- | --- |
| **Time to first audio** — true user speech offset → first frame leaving the sink | **The headline.** The sub-second target. Measured from the user's mouth, not from the endpointer's decision, so aggressive endpointing cannot hide inside it |
| Stage decomposition — endpoint / ASR-final / LLM-first-token / TTS-first-frame / sink | Where the budget actually goes. Reported as a stacked breakdown per turn |
| **Barge-in stop latency** — true onset → last frame emitted | The second headline. What "interrupts gracefully" has to mean numerically |
| **Grounding-probe pass rate** | **The second headline correctness number.** Exact-graded. The metric the frontier is plotted against |
| State divergence — characters in history never acoustically emitted | The mechanism behind the probe failures, measured directly rather than inferred |
| False barge-in rate | Backchannels ("mhm", "right") that wrongly stopped the agent. The cost of a fast VAD |
| Missed barge-in rate | Real interruptions that did not stop the agent |
| Talk-over duration | Simultaneous speech after a true onset. What the user experiences as rudeness |
| Wasted tokens / wasted TTS frames | Generated-but-never-spoken. The compute price of speculation |
| Speculation win rate | Turns where an early LLM start was still valid at ASR-final. The upside of the same bet |
| Sink under-runs | Frames that missed their deadline. Guards against "fast but choppy" |
| ASR instability harm | Turns answered from a partial that the final transcript contradicted |

## Evaluation protocol

Dialogue scripts are generated from seeds and split four ways with no overlap. Seed
ranges are fixed in code so the split cannot drift.

- **suite** — the reported set: scripted dialogues covering clean turns, mid-sentence
  barge-ins, backchannels, and grounding probes.
- **stress** — adversarial timing only: barge-in on chunk boundaries, during the
  first audio frame, during the endpointer's confirmation window.
- **calib** — used only to fit the mock backends' latency profiles to the Phase 0f
  measurements. Never reported.
- **dev** — prompt and format development. Never reported.

Every arm sees byte-identical audio and identical timing. Each configuration is run
under N=5 repetitions (the real clock makes runs non-identical) and reported as a
median with a bootstrap CI over turns; tail latency is reported as p95, because a
voice agent is judged by its worst turns.

## Phases

- [x] **Phase 0 — Substrate.** Repo, this roadmap, and the measurement layer *before*
      anything to measure: `Clock` (real + virtual), `EventLog`, the 20 ms frame
      type, and the real-time audio bus with under-run accounting. **Done**, 42
      tests. The sink already implements the spoken-prefix contract end to end,
      including the hardware-buffer subtlety described below.
- [x] **Phase 0f — Falsification probe.** Isolated time-to-first-output for real
      Whisper `base.en`, Qwen2.5-1.5B and Piper on `nedc_012`. **Done.** The
      target survives with room to spare — and the result moved the project's
      centre of gravity. See "What Phase 0f measured" below.
- [x] **Phase 1 — Mock components + `half-duplex`.** Deterministic STT/LLM/TTS on
      the Phase 0f profiles, the scripted interlocutor, the turn state machine and
      the floor arm end to end. **Done.**
- [x] **Phase 2 — Full duplex.** Concurrent listen-while-speaking, energy VAD,
      cancellation propagating LLM → TTS → sink, and the spoken-prefix contract
      with the sink's flush point plumbed back to a character offset. **Done** —
      the naive-state ablation reproduces the target failure exactly.
- [x] **Phase 3 — Live timeline (`fdx play`).** Per-turn swimlanes for user speech,
      ASR partials/finals, LLM tokens, TTS frames, sink output and cancellation,
      with the latency breakdown under each turn. **Done.** `fdx run` compares all
      arms on one dialogue.
- [ ] **Phase 4 — Real backends.** faster-whisper, Qwen2.5 with a cancellable
      streaming generate, and Piper, each behind the Phase 1 interfaces with no
      change to the orchestrator.
- [ ] **Phase 5 — Policies.** The five arms, semantic endpointing, and backchannel
      discrimination (the thing that makes a fast VAD usable).
- [ ] **Phase 6 — Dialogue suite.** Script generator, rendered audio fixtures,
      grounding probes, exact graders, and the adversarial `stress` split.
- [ ] **Phase 7 — The experiment.** All arms × both splits × 5 repetitions, on the
      real clock, mock and real backends.
- [ ] **Phase 8 — Analysis + report.** The latency/grounding frontier, stage
      decomposition, bootstrap CIs, tail latency, and findings derived from the
      numbers. Markdown + self-contained HTML + JSON.

## What Phases 1-3 changed

The duplex loop works, and the ablation reproduces the failure the project was
built to measure. On `barge_in`, mock backends, virtual clock:

| Arm | 1st audio | Stop | Missed | False | Divergence | Discarded |
| --- | --- | --- | --- | --- | --- | --- |
| `half-duplex` | 1460 ms | — | **1** | 0 | 0 | 0 ms |
| `duplex-conservative` | 1220 ms | 300 ms | 0 | 0 | 0 | 2440 ms |
| `duplex-fast` | 630 ms | 120 ms | 0 | 0 | **0** | 2480 ms |
| `duplex-fast-naive-state` | 630 ms | 120 ms | 0 | 0 | **49 chars** | 2480 ms |
| `oracle` | 390 ms | 40 ms | 0 | 0 | 0 | 2320 ms |

The last two rows are the point. Identical latency, identical stop time,
identical audio, identical 25 characters heard — and one of them carries "and
the second is mushroom risotto" in its history, which the user never received.
No column a latency benchmark reports distinguishes them.

`half-duplex` fails differently and just as invisibly: it never hears the
interruption at all, so the user's turn is silently dropped. Its latency looks
merely mediocre.

On the wall clock the same arm reaches **779 ms** and **500 ms** first audio,
about 19 ms above the calibrated profile — that gap is the orchestrator's own
scheduling overhead, and it is the part the virtual clock cannot show.

Four defects surfaced, all found by running rather than by inspection:

1. **Turn numbering ran behind the events that caused the turn.** The counter
   advanced at `TURN_START`, so `ENDPOINT_DECIDED` and `ASR_FINAL` were filed
   under the *previous* turn. `metrics` then paired a turn's audio with the next
   turn's ASR and reported **negative** first-audio latency. The turn now begins
   at the endpoint decision. A plausible-looking positive number here would have
   been much worse than the obvious negative one.
2. **The agent interrupted itself.** The endpoint fires while the VAD is still
   inside its hangover window, so `is_speech` is still true and carries a
   speech run hundreds of milliseconds long — belonging to the utterance the
   agent is *about to answer*. Any arm with a short confirmation window barged in
   on itself before speaking a word. Barge-in now requires a speech run that
   *began* after the reply did. This is a property of full duplex, not of the
   mocks: it will reappear with a real VAD.
3. **That self-interruption deadlocked the session.** The cancellation landed
   while `_respond` was still awaiting the ASR, before its `try/finally`, so
   `agent_reply_end` was never signalled and the scripted interlocutor waited on
   it forever. The virtual clock turned the deadlock into an infinite loop at
   full CPU rather than a hang, which is how it was found.
4. **The microphone stopped with the script.** The last utterance's endpoint
   threshold could not elapse, so the final turn went unanswered — an artefact of
   the harness that looked exactly like an arm failing. The interlocutor now
   publishes silence indefinitely and the session owns termination.

**The VAD hangover is a hard floor under every arm.** Silence is not observable
until the hangover expires, so an arm configured with a 10 ms endpoint threshold
still waits 120 ms. This is why `oracle` bypasses the detector entirely rather
than merely setting the threshold to zero — a ceiling arm that inherits the
detector's floor is not a ceiling. It also bounds the sweep: below ~120 ms the
endpoint axis stops moving the headline, and the hangover becomes the thing to
tune.

## What Phase 0f measured

One A40 on `nedc_012`, five spoken utterances, warm unless stated. Piper
synthesises the user's speech and Whisper transcribes it, so the ASR never sees
the reference text.

| Stage | Cold | Warm median | Warm p95 |
| --- | --- | --- | --- |
| TTS time to first chunk (Piper, CPU) | 740 ms | **122 ms** | 125 ms |
| STT final decode (Whisper `base.en`, A40) | 138 ms | **23 ms** | 26 ms |
| LLM time to first token (Qwen2.5-1.5B, A40) | 433 ms | **66 ms** | 66 ms |

Serial floor at a 250 ms endpoint threshold: **460 ms median, 466 ms p95,
against a 1000 ms target.** Sub-second is reachable, and it is not close. Three
consequences, one of which changes the experiment.

**1. The dominant latency term is a policy choice, not a model cost.** The
250 ms endpoint wait is 54% of the budget — larger than STT, LLM and TTS
*combined* (210 ms). Making the models faster is nearly pointless; the entire
lever is how long the endpointer waits before declaring the turn over. That is
precisely the knob that trades against interruption correctness, so the tension
this project was built to measure is not hypothetical: it is where all the
latency lives. The experiment's primary sweep axis is therefore the endpoint
threshold, not the model size.

The corollary is uncomfortable and has to be stated: at a **700 ms** threshold
the conservative arm still lands at ~910 ms, i.e. *every* arm hits sub-second on
this hardware. First-audio latency alone will not separate the arms. The
separation has to come from barge-in stop latency and the grounding-probe rate,
which is the argument the project was making anyway — now forced by measurement
rather than asserted.

**2. Nothing downstream can starve the sink.** Whisper runs at 0.009× real time
and Piper at 0.049×, and the LLM emits a token every 21 ms (p95 43 ms) against a
speech rate near 270 ms per token. Generation outruns speech by more than 10×.
Any under-run seen later is therefore a scheduling or cancellation bug in our
own code, not a model that could not keep up — which makes `SINK_UNDERRUN` a
sharp diagnostic instead of an expected background rate.

**3. Streaming partials are effectively free.** Decoding a growing buffer costs
19 ms at 1 s and 23 ms at 2 s. A hypothesis can be refreshed every frame if
wanted, so "partials are expensive" is not available as an excuse for a slow
endpointer, and the `duplex-fast` arm's semantic endpointing has a real-time
budget to work inside.

**Cold start is the one place the target is missed, by a lot.** Summed cold
latencies are 1311 ms, so an unwarmed first turn lands near 1.5 s — 3× the warm
figure. Reporting only warm numbers without saying so would hide a
user-visible failure on the single most important turn of a session. The session
loop warms all three components before accepting audio, and Phase 8 reports first
turn separately from steady state rather than averaging it away.

*(Raw: `bench/floors.json`, log `bench/probe-292908.log`.)*

## What Phase 0 changed

Two things surfaced while building the substrate that would each have produced a
wrong number, and neither was visible from the design.

1. **The hardware buffer belongs in the spoken prefix.** The obvious
   implementation of `flush()` truncates the transcript at the last frame that
   has already played. That is wrong in both directions at once: frames sitting
   in the DAC cannot be recalled, so they *are* heard (the prefix is too short),
   and they keep playing after the flush (stop latency is longer than reported).
   `PlaybackSink` models the buffer explicitly and `FlushPoint.spoken_char_end`
   looks ahead to the last *committed* frame, not the last played one. With a
   3-frame buffer that is a 60 ms, ~3-word difference in what the agent believes
   it said — in exactly the situation the experiment is about.
2. **A missed tick must abandon its deadline, not fire late.** The first
   `Deadlines` implementation re-anchored to `now - period`, which left the next
   deadline already in the past and reported every subsequent frame as late. A
   single 100 ms stall would have poisoned the rest of the session's real-time
   statistics. Ticks now re-anchor to the first grid instant strictly after
   `now`, and the abandoned ones are counted as skips.

Both are pinned by tests that assert the *numbers*, not just the behaviour, so a
regression shows up as a failed assertion rather than a plausible-looking result.

## Known limitations

*(Written from results, not hopes. Populated as phases land.)*

- **No acoustic echo path.** The simulated bus delivers the user's audio to the STT
  input clean, with no bleed from the agent's own output. A real microphone hears the
  agent's speaker, so real barge-in detection additionally has to survive echo
  cancellation failure. Every barge-in number here is therefore an upper bound on
  real-world performance, not an estimate of it.
- **Text-domain reasoning only.** No paralinguistics: prosody, emotion, overlap
  hesitation and turn-taking cues are absent from the input, and the endpointer sees
  only energy and text. Full-duplex speech-to-speech models use exactly those cues.
- **Sub-second is defined here as first *audio*, not first *useful word*.** A reply
  starting with "Sure!" hits the target trivially — and Phase 0f confirmed
  Qwen does exactly that, opening two of five replies with "Sure". Phase 8
  reports time-to-first-content-word alongside, so filler cannot buy the headline.
- **The measured floor is optimistic by construction.** Phase 0f timed each
  component alone, with the GPU otherwise idle. In the real pipeline Whisper
  decodes partials *while* the LLM generates *while* Piper synthesises, all
  contending for the same device. The 460 ms figure is a lower bound that the
  full system cannot beat, not a prediction of what it will achieve.
- **Whisper is fed clean synthetic speech.** Piper output has no background
  noise, no disfluency, no overlapping talker and no channel distortion, so the
  ASR job here is easier than a real microphone's. One error still appeared in
  five utterances ("Set a timer" → "at a timer"), which is a useful reminder
  that endpointing on an unstable partial is a real risk, not a theoretical one.
- **Grounding probes cannot yet be graded behaviourally.** The mock LLM answers
  from a canned table, so its reply does not depend on its context and the
  `grounding` dialogue's probe turn produces the same words under both state
  policies. The failure is currently measured *structurally* — via
  `divergence_chars`, i.e. whether unheard text is in the history at all — which
  is a sound proxy but not the behavioural claim. Grading a back-reference the
  user never heard requires a context-sensitive model, so `grade.py` lands in
  Phase 6 against the real backend, and the probe rate is not reported until
  then.
- **The energy VAD cannot tell "mhm" from "no, I meant Tuesday".** Both are
  speech-shaped energy, so `duplex-fast` stops for backchannels — a measured
  false-barge-in rate of 1/1 on the `backchannel` dialogue. That is a real cost
  of a 120 ms confirmation window and not a bug, but it means the fast arm's
  barge-in numbers are optimistic until the Phase 5 classifier exists.
- **The GPU nodes have no DNS**, and neither `HF_HUB_OFFLINE=1` nor
  `local_files_only=True` actually avoids the network on transformers 4.57 /
  huggingface_hub 0.36 — both still issue a request to `/api/models/<repo>`.
  Models are pre-fetched from the login node and repo ids are resolved to
  absolute snapshot paths before loading. Cost: adding a model to the experiment
  is a two-step operation and cannot be done from inside a batch job.

## Layout

```
src/fdx/
  clock.py        RealClock / VirtualClock — the single time source
  events.py       EventLog, typed event records, JSONL persistence
  audio/          frame.py (20ms PCM), bus.py (real-time transport + under-runs),
                  sim_user.py (scripted speaker, ground truth), sink.py (playback + flush point)
  stt/            base.py, mock.py, whisper.py
  vad/            base.py, energy.py, silero.py, backchannel.py
  llm/            base.py, mock.py, hf.py  (cancellable streaming generate)
  tts/            base.py, mock.py, piper.py  (per-clause, char-span tagged frames)
  orchestrator/   turn.py (state machine), policy.py (the arms), session.py (duplex loop)
  state.py        ConversationState — the spoken-prefix contract
  dialogues.py    Script generator, timing directives, splits
  grade.py        Exact graders for grounding probes
  metrics.py      Every metric, derived from EventLog only
  timeline.py     The live ASCII swimlane renderer
  experiment.py   Arms × splits × repetitions
  analysis.py     Frontier, bootstrap CIs, tail latency
  report.py       Markdown + HTML + JSON
  cli.py          probe | play | run | sweep | report
```
