# End-to-End Guide

The project is structured as a measurement-first pipeline: build the clock and
event substrate before any models, falsify the sub-second target on real GPU
hardware before building the orchestrator, calibrate deterministic mocks to
those real measurements, and then run all arms through one unified session
factory.

```mermaid
flowchart LR
  A["Phase 0: Substrate<br/>Clock, EventLog, AudioBus, Sink"] --> B["Phase 0f: GPU Floor Probe<br/>scripts/probe_floors.py"]
  B --> C["bench/floors.json<br/>src/fdx/calibration.py"]
  C --> D["Phases 1–3: Duplex Loop<br/>python -m fdx run / play"]
  D -.-> E["Phases 4–5: Real Backends<br/>& Policies (planned)"]
  E -.-> F["Phases 6–8: Suite, Graders<br/>& Frontier Report (planned)"]
```

| Stage | Command / Script | Output | Needs |
| --- | --- | --- | --- |
| Substrate & unit tests | `pytest` / `pytest -m ""` | 68 fast / 74 total tests | CPU, 2 s / 77 s |
| GPU falsification probe | `scripts/probe_floors.py` (or `sbatch scripts/probe.sbatch`) | `bench/floors.json` | 1× GPU + pre-fetched models |
| Inspect arms & dialogues | `python -m fdx arms` / `python -m fdx dialogues` | stdout | CPU, instant |
| Compare all arms | `python -m fdx run --dialogue barge_in` | stdout or `--json` | CPU (virtual or `--real`) |
| Render turn swimlanes | `python -m fdx play --arm duplex-fast --dialogue barge_in` | ASCII timeline + optional `--out` JSONL | CPU (virtual or `--real`) |
| Real-backend sweeps *(planned)* | Phases 4–8 | `runs/` reports | GPU + real backends |

---

## 1. Verify the measurement substrate

Before measuring any model, verify that the clock, tick scheduler, event log,
real-time audio bus, playback sink, and full-duplex orchestrator satisfy all
four contracts:

```bash
pytest          # 68 virtual-clock tests, ~2 s
pytest -m ""    # all 74 tests including 6 wall-clock tests, ~77 s
```

The test suite pins specific numbers — including that `PlaybackSink.flush()`
counts frames already committed to the hardware buffer as *heard*, and that
`Deadlines.tick()` abandons missed ticks rather than firing them in a burst.

---

## 2. Run the Phase 0f falsification probe (GPU)

The probe times Whisper `base.en`, `Qwen2.5-1.5B-Instruct`, and Piper TTS in
isolation for **time to first output**, reporting cold and warm latencies
separately:

```bash
python scripts/probe_floors.py \
  --device cuda \
  --whisper base.en \
  --whisper-dir models/whisper \
  --llm Qwen/Qwen2.5-1.5B-Instruct \
  --endpoint-ms 250 \
  --out bench/floors.json
```

On a Slurm cluster, `scripts/probe.sbatch` wraps the same invocation. See
[Running the GPU floor probe](guides/cluster.md) for offline model pre-fetching
and cluster adaptation.

The committed result in `bench/floors.json` (460.1 ms warm median, 466.4 ms
p95) is encoded into `src/fdx/calibration.py` so the mock backends reproduce
the exact critical path of the real hardware.

---

## 3. Inspect the configured arms and dialogues

```bash
python -m fdx arms
python -m fdx dialogues
```

Every arm is an immutable `Policy` dataclass in `src/fdx/orchestrator/policy.py`,
not a separate code path. The four development dialogues (`clean`, `barge_in`,
`backchannel`, `grounding`) live in `src/fdx/dialogues.py`.

---

## 4. Compare all arms on each scenario

```bash
python -m fdx run --dialogue clean
python -m fdx run --dialogue barge_in
python -m fdx run --dialogue backchannel
python -m fdx run --dialogue grounding
```

Pass `--json` for machine-readable output, `--arms duplex-fast,duplex-fast-naive-state`
to run a subset, `--hw-frames 3` to simulate a 60 ms uncancellable DAC buffer,
or `--real` to run on `RealClock` instead of `VirtualClock`.

---

## 5. Render per-turn swimlanes and dump an event log

```bash
python -m fdx play \
  --arm duplex-fast \
  --dialogue barge_in \
  --out runs/barge_in_fast.jsonl
```

Every timestamped event (`USER_SPEECH_ONSET`, `ENDPOINT_DECIDED`, `ASR_FINAL`,
`LLM_FIRST_TOKEN`, `TTS_FIRST_FRAME`, `SINK_FIRST_FRAME`, `BARGE_IN_DETECTED`,
`SINK_FLUSHED`, `STATE_COMMITTED`, …) is written to the JSONL file and can be
reloaded offline with `EventLog.read_jsonl(...)` and re-scored with
`fdx.metrics.compute(...)`.

---

## 6. Upcoming stages (Phases 4–8)

Once real streaming backends (`faster-whisper`, cancellable `Qwen2.5`, Piper
per-clause synthesis) are wired behind the existing `StreamingSTT`,
`StreamingLLM`, and `StreamingTTS` interfaces, the same `Session` loop and
`EventLog` metrics will run unchanged across:

- **Phase 5:** semantic endpointing and backchannel discrimination so
  `duplex-fast` stops interrupting on `"mhm"`.
- **Phase 6:** seeded dialogue suite (`suite` and `stress` splits) with
  pre-rendered audio fixtures and exact behavioural grounding graders.
- **Phases 7–8:** N=5 real-clock repetitions across all arms, bootstrap CIs,
  p95 tail latencies, and the latency vs. grounding-correctness frontier report.
