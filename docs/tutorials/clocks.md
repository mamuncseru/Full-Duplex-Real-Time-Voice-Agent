# 04 · Virtual vs. real clock

**Goal:** sweep the primary latency knob (`endpoint_silence_ms`), observe the
VAD hangover floor, and compare `VirtualClock` against `RealClock`.

---

## Sweeping the endpoint threshold hits the VAD hangover floor

Phase 0f showed that `endpoint_silence_ms` is 54% of the warm latency budget.
Sweep it across five values on the `clean` dialogue using `Policy.with_()`:

```python
from fdx.metrics import compute
from fdx.orchestrator.policy import DUPLEX_FAST
from fdx.runner import run_virtual_session

for ep in (50.0, 120.0, 250.0, 500.0, 700.0):
    p = DUPLEX_FAST.with_(name=f"ep-{int(ep)}", endpoint_silence_ms=ep)
    r = run_virtual_session(p, "clean")
    m = compute(r.log, r.sink_stats, r.is_mock)
    print(
        f"endpoint={ep:5.0f}ms  "
        f"median_first_audio={m.median('first_audio_ms'):6.1f}ms  "
        f"endpoint_stage={m.median('endpoint_ms'):5.1f}ms"
    )
```

```text
endpoint=   50ms  median_first_audio= 590.0ms  endpoint_stage=100.0ms
endpoint=  120ms  median_first_audio= 590.0ms  endpoint_stage=100.0ms
endpoint=  250ms  median_first_audio= 730.0ms  endpoint_stage=240.0ms
endpoint=  500ms  median_first_audio= 970.0ms  endpoint_stage=480.0ms
endpoint=  700ms  median_first_audio=1170.0ms  endpoint_stage=680.0ms
```

Look at the first two rows: lowering `endpoint_silence_ms` from `120 ms` to
`50 ms` does **nothing** (`endpoint_stage` stays pinned at `100.0 ms`, and
`median_first_audio` stays at `590.0 ms`).

Why? `EnergyVAD` uses `vad_hangover_frames = 6` (120 ms). Silence is not
observable until the hangover expires, so the hangover is a hard floor under
every non-oracle arm. Below ~120 ms, tuning the endpoint threshold stops moving
the headline and `vad_hangover_frames` becomes the active knob.

---

## Running on the wall clock (`--real`)

`VirtualClock` executes a 10-second dialogue in a few milliseconds and produces
byte-identical numbers on every run. That makes it ideal for tests and sweeps
of control-flow logic, but it **hides scheduling jitter, GIL contention, and
event-loop overhead**.

Pass `--real` to run the exact same orchestrator on `RealClock`:

```bash
python -m fdx play --arm duplex-fast --dialogue barge_in --real
```

Or in Python via `run_real_session("duplex-fast", "barge_in")`. On `RealClock`,
`duplex-fast` typically lands ~15–20 ms above the virtual-clock numbers
(e.g. `779 ms` vs. `760 ms` on turn 1 of `barge_in`), which is the
orchestrator's own asyncio scheduling overhead.

!!! note "Reportability guard"
    `SessionMetrics.reportable` is `True` **only** when `log.is_real` is `True`
    and `is_mock` is `False`. Neither virtual-clock runs nor mock-backend runs
    can be reported as system latency measurements.
