# Full-Duplex Real-Time Voice Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-0891b2)](https://mamuncseru.github.io/Full-Duplex-Real-Time-Voice-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)

A full-duplex voice agent that listens and speaks at the same time — streaming
STT, streaming LLM, streaming TTS, barge-in with mid-sentence cancellation, and
sub-second time-to-first-audio — built as an instrumented benchmark to measure
the **latency vs. grounding-correctness frontier** under interruption.

📖 **Documentation:** <https://mamuncseru.github.io/Full-Duplex-Real-Time-Voice-Agent/>

## The question

> Every technique that buys latency also increases the amount of speech the
> agent believes it delivered but did not. Does that cost appear anywhere in
> the numbers people report — and what is the actual exchange rate?

Cutting time-to-first-audio means committing earlier: shorter endpoint silence,
speculative LLM starts, and per-clause TTS synthesis. When the user barges in,
unplayed audio is discarded — and if conversation history records what the LLM
*generated* instead of what the playback sink *emitted*, the agent's context
diverges from what the user actually heard. That failure is invisible to every
latency metric.

## Headline result

### 1. Real-model serial floor (Phase 0f, one A40)

Measured in isolation on `nedc_012` (Piper TTS on CPU, Whisper `base.en` and
`Qwen2.5-1.5B-Instruct` on one A40, 5 spoken utterances, `bench/floors.json`):

| Stage | Cold | Warm median | Warm p95 |
| --- | --- | --- | --- |
| Endpoint silence (policy knob) | — | 250.0 ms | 250.0 ms |
| STT final decode (Whisper `base.en`, A40) | 138.0 ms | **22.7 ms** | 25.6 ms |
| LLM time to first token (`Qwen2.5-1.5B`, A40) | 432.5 ms | **65.6 ms** | 65.9 ms |
| TTS time to first chunk (Piper, CPU) | 739.7 ms | **121.8 ms** | 124.9 ms |
| **Serial total (target: 1000 ms)** | **1310.2 ms** *(models only)* | **460.1 ms** | **466.4 ms** |

**Two findings changed the experiment:**

- **Policy dominates models.** The 250 ms endpoint wait is **54%** of the warm
  budget — larger than STT, LLM, and TTS combined (210 ms). The primary sweep
  axis is therefore the endpoint threshold, not model size.
- **Cold start misses the target by 3×.** Unwarmed models sum to 1310 ms before
  any endpoint wait, so the session warms all three components before accepting
  audio and reports first-turn latency separately from steady state.

### 2. Duplex loop & state-divergence ablation (Phases 1–3, calibrated mocks)

On the `barge_in` dialogue (`python -m fdx run --dialogue barge_in`, virtual
clock, calibrated to Phase 0f):

| Arm | 1st audio | Stop | Missed | False | Divergence | Wasted audio |
| --- | --- | --- | --- | --- | --- | --- |
| `half-duplex` | 1460 ms | — | **1** | 0 | 0 chars | 0 ms |
| `duplex-conservative` | 1220 ms | 300 ms | 0 | 0 | 0 chars | 2440 ms |
| `duplex-fast` | 630 ms | 120 ms | 0 | 0 | **0 chars** | 2480 ms |
| `duplex-fast-naive-state` | 630 ms | 120 ms | 0 | 0 | **49 chars** | 2480 ms |
| `oracle`* | 390 ms | 40 ms | 0 | 0 | 0 chars | 2320 ms |

`duplex-fast` and `duplex-fast-naive-state` differ in **one field**
(`StatePolicy.SPOKEN_PREFIX` vs. `StatePolicy.FULL_GENERATION`). They produce
identical latency, identical stop time, and identical audio — yet the naive arm
writes 49 unspoken characters (*"sage butter, and the second is mushroom
risotto."*) into conversation history. Full real-backend experiments (Phases
4–8) are not yet run. See
[Results](https://mamuncseru.github.io/Full-Duplex-Real-Time-Voice-Agent/results/)
for every table and limitation.

## Quick start

```bash
git clone https://github.com/mamuncseru/Full-Duplex-Real-Time-Voice-Agent.git
cd Full-Duplex-Real-Time-Voice-Agent
pip install -r requirements.txt

pytest                                                # 68 fast tests (CPU only)
pytest -m ""                                          # all 74 tests incl. wall-clock
PYTHONPATH=src python -m fdx run --dialogue barge_in  # compare all 5 arms
PYTHONPATH=src python -m fdx play --arm duplex-fast --dialogue barge_in
```

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Spoken prefix:** history records what the playback sink *emitted* (including committed hardware-buffer frames), not what the LLM generated | `PlaybackSink.flush()` → `FlushPoint.spoken_char_end` → `ConversationState` |
| **Single clock:** no component reports its own latency; every metric is derived after the run from one monotonic `EventLog` | `fdx.metrics.compute` refuses self-reported durations |
| **Real-time transport:** late frames are recorded late and never caught up; under-runs are first-class metrics | `Deadlines`, `AudioBus`, `PlaybackSink` (`SINK_UNDERRUN`) |
| **Ground-truth interlocutor:** a scripted user on the 20 ms frame bus knows exact speech onset and offset to the sample | `SimUser` emits `USER_SPEECH_ONSET` / `USER_SPEECH_OFFSET` |

## Status

| Phase | State |
| --- | --- |
| 0: Measurement substrate (`Clock`, `EventLog`, 20 ms bus, `PlaybackSink`) | ✅ Done |
| 0f: Real-model falsification probe (Whisper + Qwen2.5-1.5B + Piper on A40) | ✅ Done |
| 1–3: Calibrated mocks, full-duplex loop, spoken-prefix contract, `fdx play` / `fdx run` | ✅ Done |
| 4–5: Real streaming backends, semantic endpointing, backchannel classifier | ⏳ Not started |
| 6–8: Dialogue suite, exact grounding graders, real-clock sweeps, final report | ⏳ Not started |

The full plan, design decisions, defects found, and known limitations are in
[ROADMAP.md](ROADMAP.md).

## Layout

```
src/fdx/
  clock.py        RealClock / VirtualClock + Deadlines tick scheduler
  events.py       EventLog, typed Ev records, JSONL persistence
  calibration.py  Phase 0f latency constants used by mock backends
  audio/          20 ms PCM frames, real-time AudioBus, SimUser, PlaybackSink
  stt/            StreamingSTT interface + calibrated MockSTT
  vad/            VAD interface + EnergyVAD with onset/hangover tracker
  llm/            Cancellable StreamingLLM interface + calibrated MockLLM
  tts/            Char-span tagged StreamingTTS + clause splitter + MockTTS
  orchestrator/   Policy arms + concurrent async Session duplex loop
  state.py        ConversationState (SPOKEN_PREFIX / FULL_GENERATION / DROP)
  dialogues.py    Scripted dialogues with timing anchors (clean, barge_in, backchannel, grounding)
  metrics.py      All metrics derived solely from EventLog
  timeline.py     ASCII per-turn swimlane renderer
  runner.py       Unified session factory for tests, CLI, and experiments
  cli.py          python -m fdx {play,run,arms,dialogues}
scripts/          Phase 0f falsification probe (probe_floors.py + probe.sbatch)
bench/            Committed Phase 0f measurement JSON (floors.json)
tests/            74 tests (68 virtual-clock + 6 real-time wall-clock)
docs/             This project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
