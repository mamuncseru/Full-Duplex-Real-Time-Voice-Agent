# 03 · Reading the event log

**Goal:** inspect the single-clock `EventLog` directly, verify how
`fdx.metrics.compute` derives stage durations, and save/replay a trace as
JSONL.

---

## Every timestamp lives in one log

Under Contract #2, no component computes a duration about itself. Every stage
only calls `log.emit(Ev.<TYPE>, source=..., **data)`.

Run a session and print the key events for turn 1:

```python
from fdx.events import Ev
from fdx.runner import run_virtual_session

r = run_virtual_session("duplex-fast", "barge_in")
print("total events:", len(r.log), "clock:", r.log.clock_kind, "is_real:", r.log.is_real)

keep = (
    Ev.ENDPOINT_DECIDED,
    Ev.ASR_FINAL,
    Ev.LLM_FIRST_TOKEN,
    Ev.TTS_FIRST_FRAME,
    Ev.SINK_FIRST_FRAME,
    Ev.BARGE_IN_DETECTED,
    Ev.SINK_FLUSHED,
    Ev.STATE_COMMITTED,
)
for ev in r.log.select(turn=1):
    if ev.type in keep:
        print(f"  t={ev.t:6.3f}s  {ev.type.value:20s}  {ev.source:12s}  {ev.data}")
```

```text
total events: 58 clock: virtual is_real: False
  t= 2.640s  endpoint_decided      endpointer    {'silence_ms': 260, 'threshold_ms': 250.0, 'oracle': False}
  t= 2.663s  asr_final             stt           {'text': 'what should i cook tonight', 'audio_ms': 1340.0}
  t= 2.729s  llm_first_token       llm           {'piece': 'The'}
  t= 3.129s  tts_first_frame       tts           {'char_start': 0}
  t= 3.160s  sink_first_frame      sink          {'char_start': 0, 'frame_seq': 0}
  t= 4.420s  barge_in_detected     vad           {'speech_ms': 120, 'confirm_ms': 120.0}
  t= 4.420s  sink_flushed          sink          {'t': 4.42, 'spoken_char_end': 25, 'frames_played': 64, 'frames_committed': 1, 'frames_dropped': 124, 'audio_ms_heard': 1300, 'audio_ms_wasted': 2480}
  t= 4.420s  state_committed       state         {'interrupted': True, 'generated_chars': 74, 'spoken_chars': 25, 'committed_chars': 25, 'divergence': 0, 'policy': 'spoken_prefix'}
```

Subtract adjacent timestamps to see the exact stage decomposition:

- `asr_final - endpoint_decided` = `2.663 - 2.640` = **23 ms** (Phase 0f STT floor)
- `llm_first_token - asr_final` = `2.729 - 2.663` = **66 ms** (Phase 0f LLM TTFT floor)
- `tts_first_frame - llm_first_token` = `3.129 - 2.729` = **400 ms** (clause assembly + 122 ms TTS first chunk)
- `sink_first_frame - tts_first_frame` = `3.160 - 3.129` = **31 ms** (waiting for the next 20 ms frame tick + 1-frame hardware buffer)
- `sink_flushed`: 64 frames played + 1 frame committed in DAC = 1300 ms heard (`spoken_char_end = 25`), while 124 pending frames (`2480 ms`) were discarded.

---

## Persist and replay a trace

Save any CLI run to JSONL with `--out`:

```bash
python -m fdx play --arm duplex-fast --dialogue barge_in --out runs/trace.jsonl
```

Reload it offline as a read-only `ReplayLog` and pass it to `fdx.metrics.compute`:

```python
from fdx.events import EventLog
from fdx.metrics import compute

replay = EventLog.read_jsonl("runs/trace.jsonl")
metrics = compute(replay)
print(metrics.summary())
```

Because `ReplayLog` preserves the header metadata (`clock`, `is_real`,
`session_id`), `metrics.reportable` remains `False` for virtual-clock logs even
after round-tripping through disk.

**Next:** [04 · Virtual vs. real clock](clocks.md)
