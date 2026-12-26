# Getting Started

This page takes you from a fresh clone to comparing all five policy arms and
rendering per-turn swimlanes in a few minutes. Nothing here needs a GPU, a
model download, or a microphone.

!!! warning "Work in progress"
    Phases 0, 0f, and 1–3 are complete: the measurement substrate, the real-model
    GPU floor probe (`bench/floors.json`), the calibrated mock backends, the
    full-duplex async orchestrator, and the `fdx` CLI. Real streaming backends
    (Phase 4), semantic endpointing and backchannel classification (Phase 5),
    and the full real-clock benchmark with grounding graders (Phases 6–8) are
    still to come. See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.11 or later** (developed on 3.11.12).
- For mock runs and the full test suite: `numpy`, `pyyaml`, `matplotlib`, and
  `pytest`.
- Only needed for the Phase 0f GPU floor probe (`scripts/probe_floors.py`) and
  upcoming real backends: `torch >= 2.2`, `transformers >= 4.40`,
  `huggingface_hub`, `faster-whisper`, `piper-tts`, `onnxruntime`, `soundfile`,
  and `silero-vad`.

## Install

```bash
git clone https://github.com/mamuncseru/Full-Duplex-Real-Time-Voice-Agent.git
cd Full-Duplex-Real-Time-Voice-Agent

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

If you only want to run the mock orchestrator, CLI, and test suite on a CPU
without installing PyTorch or Whisper:

```bash
pip install numpy pyyaml matplotlib pytest
```

There is no package to install. Set `PYTHONPATH` once so `python -m fdx` finds
`src/fdx/`:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Run the test suite

```bash
pytest
```

`pytest.ini` excludes wall-clock tests by default (`-m "not realtime"`), so this
runs **68 passed, 6 deselected** in under two seconds on CPU.

To include the 6 wall-clock real-time tests (`tests/test_realtime.py`, which
run on `RealClock` and verify frame pacing, tick skips, and live scheduling
overhead):

```bash
pytest -m ""
```

You should see **74 passed** (takes ~75 seconds because the dialogues run at
wall-clock pace).

---

## Step 2: Compare all five arms

```bash
python -m fdx run --dialogue barge_in
```

This runs all five policies on the `barge_in` development dialogue using the
Phase 0f calibrated mock backends and the virtual clock:

```text
dialogue: barge_in   clock: virtual

  arm                     turns 1st audio stop   intr false miss diverge wasted  unansw
  --------------------------------------------------------------------------------------
  half-duplex             1     1460.0    None   0    0     1    0       0.0     1
  duplex-conservative     2     1220.0    300.0  1    0     0    0       2440.0  0
  duplex-fast             2     630.0     120.0  1    0     0    0       2480.0  0
  duplex-fast-naive-state 2     630.0     120.0  1    0     0    49      2480.0  0
  oracle                  2     390.0     40.0   1    0     0    0       2320.0  0

  1st audio = user's true speech offset -> first audio out (ms, median)
  stop      = true barge-in onset -> last audio out (ms, median)
  diverge   = characters in history the user never heard
  unansw    = user utterances that never got a reply
```

Notice the two middle rows: `duplex-fast` and `duplex-fast-naive-state` tie on
every timing column (`630.0 ms` first audio, `120.0 ms` stop, `2480.0 ms`
discarded audio), yet the naive arm writes **49 unspoken characters** into
conversation state.

---

## Step 3: Watch a session on a shared time axis

```bash
python -m fdx play --arm duplex-fast --dialogue barge_in
```

This renders one ASCII swimlane diagram per turn — `user`, `stt`, `llm`, `tts`,
and `out` aligned on a single millisecond scale — followed by the per-stage
latency breakdown and the exact conversation history the agent will reason from
on the next turn.

Pass `--real` to run on the wall clock instead of `VirtualClock`, or `--out
runs/trace.jsonl` to save the raw `EventLog`.

---

## What next

- Walk through the full pipeline in the [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the four contracts, the five arms, and why
  the interlocutor is scripted.
- Work through the [Tutorials](tutorials/index.md), starting with
  [01 · Play a duplex session](tutorials/play-session.md).
- Inspect the Phase 0f real-model measurements and mock ablation numbers on
  [Results](results.md).
