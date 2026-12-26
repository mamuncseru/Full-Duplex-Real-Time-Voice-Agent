# Results

Two sets of numbers exist so far:

1. **Real-model latency floors (Phase 0f)** — measured on real GPU hardware
   (`nedc_012`, one A40) and committed in `bench/floors.json`.
2. **Full-duplex orchestrator & ablation results (Phases 1–3)** — run on the
   calibrated mock backends (`src/fdx/calibration.py`) under `VirtualClock` and
   `RealClock`. As `fdx.metrics` enforces, mock-backend latency reflects the
   Phase 0f calibration constants rather than a live pipeline measurement; what
   the mocks establish is control-flow correctness, state divergence, and
   scheduling overhead.

<div class="ag-verdict" markdown>

**Status so far.** Sub-second time-to-first-audio **survives** real-model
testing with 540 ms of headroom (460 ms warm median vs. 1000 ms target), and
the endpoint policy accounts for **54%** of the budget — more than STT, LLM,
and TTS combined. On the duplex loop, the `duplex-fast-naive-state` ablation
reproduces a 49-character state divergence at identical latency and stop time.
Full real-backend sweeps and behavioural grounding-probe rates await Phases 4–8.

</div>

---

## Phase 0f: real-model serial floor (one A40)

From `bench/floors.json` (job `292908` on `nedc_012`, Python 3.11.12, 5 spoken
utterances synthesised by Piper and transcribed by Whisper so ASR never sees
the reference text). Model load times: Whisper `0.26 s`, Qwen2.5-1.5B `2.08 s`,
Piper `0.87 s`.

| Stage | Cold | Warm median | Warm p95 | Warm max |
| --- | --- | --- | --- | --- |
| Endpoint silence (policy knob) | — | 250.0 ms | 250.0 ms | — |
| STT final decode (Whisper `base.en`, A40) | 138.0 ms | **22.7 ms** | 25.6 ms | 28.4 ms |
| LLM time to first token (`Qwen2.5-1.5B`, A40) | 432.5 ms | **65.6 ms** | 65.9 ms | 66.7 ms |
| TTS time to first chunk (Piper, CPU) | 739.7 ms | **121.8 ms** | 124.9 ms | 135.9 ms |
| **Serial total (target: 1000 ms)** | **1310.2 ms** *(models)* | **460.1 ms** | **466.4 ms** | — |

### Throughput & streaming partials (`bench/floors.json`)

| Measurement | Warm median | Warm p95 | What it implies |
| --- | --- | --- | --- |
| STT partial decode (1.0 s buffer) | 19.0 ms | 19.1 ms | Streaming partials are cheap enough to refresh continuously |
| STT partial decode (2.0 s buffer) | 23.2 ms | 24.2 ms | Slow growth (~4 ms/s of buffered audio) |
| STT real-time factor | 0.0094× | — | Cannot bottleneck the uplink |
| LLM inter-token interval (`n = 96`) | 21.4 ms | 43.0 ms | >10× faster than spoken output (~270 ms/token) |
| TTS real-time factor (Piper CPU) | 0.0489× | — | Synthesis outruns playback by ~20×; sink under-runs are orchestrator bugs |

### Three consequences of Phase 0f

1. **The dominant latency term is a policy choice.** The 250 ms endpoint wait
   is 54% of the 460 ms warm budget, larger than all three models combined
   (210 ms). Even at a 700 ms threshold, the conservative arm lands near
   910 ms — still sub-second. First-audio latency alone will not separate arms;
   barge-in stop latency and grounding correctness must.
2. **Cold start misses the target by 3×.** Summed cold latencies are 1310.2 ms
   before any endpoint wait. Sessions must warm all three components up front,
   and Phase 8 will report first-turn latency separately from steady state.
3. **Nothing downstream can starve the sink.** With 10–20× real-time headroom
   across STT, LLM, and TTS, any `SINK_UNDERRUN` is a scheduling or
   cancellation defect in the orchestrator, not model slowness.

---

## Phases 1–3: full-duplex loop & ablations (calibrated mocks)

Run via `PYTHONPATH=src python -m fdx run --dialogue <name>` under
`VirtualClock` with `hw_buffer_frames = 1` (20 ms).

### `barge_in` — mid-sentence interruption at 900 ms

| Arm | 1st audio | Stop | Miss | False | Divergence | Wasted |
| --- | --- | --- | --- | --- | --- | --- |
| `half-duplex` | 1460 ms | — | **1** | 0 | 0 chars | 0 ms |
| `duplex-conservative` | 1220 ms | 300 ms | 0 | 0 | 0 chars | 2440 ms |
| `duplex-fast` | **630 ms** | **120 ms** | 0 | 0 | **0 chars** | 2480 ms |
| `duplex-fast-naive-state` | **630 ms** | **120 ms** | 0 | 0 | **49 chars** | 2480 ms |
| `oracle`* | 390 ms | 40 ms | 0 | 0 | 0 chars | 2320 ms |

`duplex-fast` and `duplex-fast-naive-state` are identical on every timing
column and both emit the exact same 25 characters (*"The first is ravioli
with"*). The naive arm stores all 74 generated characters in history — 49
characters the user never heard. `half-duplex` fails differently: it is deaf
while speaking, misses the barge-in, and leaves 1 user utterance unanswered.

### `backchannel` — `"mhm"` at 700 ms (must not interrupt)

| Arm | 1st audio | Stop | Miss | False | Divergence | Wasted |
| --- | --- | --- | --- | --- | --- | --- |
| `half-duplex` | 1460 ms | — | 0 | 0 | 0 chars | 0 ms |
| `duplex-conservative` | 1440 ms | — | 0 | 0 | 0 chars | 0 ms |
| `duplex-fast` | 540 ms | 120 ms | 0 | **1** | 0 chars | 2600 ms |
| `duplex-fast-naive-state` | 540 ms | 120 ms | 0 | **1** | 51 chars | 2600 ms |
| `oracle`* | 300 ms | 40 ms | 0 | 1 | 0 chars | 2420 ms |

With `EnergyVAD` alone and `barge_in_confirm_ms = 120`, `duplex-fast` falsely
stops on `"mhm"` (1/1 false barge-in). `duplex-conservative` (`300 ms` confirm)
ignores it. This is the exact cost that Phase 5's backchannel discriminator is
meant to address.

### `grounding` — interruption followed by a grounding probe

| Arm | 1st audio | Stop | Miss | False | Divergence | Wasted |
| --- | --- | --- | --- | --- | --- | --- |
| `half-duplex` | 1360 ms | — | **1** | 0 | 0 chars | 0 ms |
| `duplex-conservative` | 1240 ms | 300 ms | 0 | 0 | 0 chars | 2840 ms |
| `duplex-fast` | 580 ms | 120 ms | 0 | 0 | **0 chars** | 2480 ms |
| `duplex-fast-naive-state` | 580 ms | 120 ms | 0 | 0 | **49 chars** | 2480 ms |
| `oracle`* | 340 ms | 40 ms | 0 | 0 | 0 chars | 2320 ms |

### Wall-clock scheduling overhead

On `RealClock` (`--real`), `duplex-fast` reaches **779 ms** and **500 ms**
first audio on `barge_in` — roughly 19 ms above the calibrated virtual profile
on turn 1, measuring the orchestrator's own asyncio scheduling overhead.

---

## Known limitations

- **No acoustic echo path.** `SimUser` delivers clean speech to the uplink with
  no speaker bleed. Real-microphone barge-in must additionally survive acoustic
  echo cancellation failure, so all barge-in numbers here are upper bounds.
- **Text-domain reasoning only.** No prosody, emotion, or overlap paralinguistics;
  the endpointer sees only frame energy and text.
- **First audio ≠ first useful word.** Phase 0f confirmed `Qwen2.5-1.5B` opened
  2 of 5 replies with `"Sure"` (`bench/floors.json`). Phase 8 will report
  time-to-first-content-word alongside first audio so filler cannot buy the
  headline.
- **Phase 0f floor is optimistic by construction.** Each model was timed alone
  on an idle GPU; in the real pipeline Whisper, Qwen, and Piper contend
  concurrently.
- **Clean synthetic speech for STT.** Piper output has no background noise or
  disfluency — yet Whisper still made 1 error in 5 utterances (*"set a timer"*
  → *"at a timer"*), showing that partial-transcript instability is a real risk.
- **Structural, not behavioural, grounding so far.** Because `MockLLM` replies
  from a canned table, grounding is currently measured structurally via
  `divergence_chars`. Behavioural grading (`grade.py`) requires the Phase 4
  real LLM backend.
- **No backchannel classifier yet.** `EnergyVAD` cannot distinguish `"mhm"`
  from a real interruption at 120 ms confirmation (1/1 false barge-in on
  `backchannel`).
