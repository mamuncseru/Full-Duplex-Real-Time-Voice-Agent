# 02 · The spoken-prefix contract

**Goal:** reproduce the load-bearing ablation (`duplex-fast` vs.
`duplex-fast-naive-state`) and see how the hardware DAC buffer affects both
stop latency and what counts as *heard*.

---

## One line of state, invisible to latency

`DUPLEX_FAST_NAIVE_STATE` is defined in `src/fdx/orchestrator/policy.py` as:

```python
DUPLEX_FAST_NAIVE_STATE = DUPLEX_FAST.with_(
    name="duplex-fast-naive-state",
    state_policy=StatePolicy.FULL_GENERATION,
)
```

Run both arms on `barge_in` and inspect the metrics alongside the assistant's
recorded turn:

```python
from fdx.runner import run_virtual_session
from fdx.metrics import compute

for arm in ("duplex-fast", "duplex-fast-naive-state"):
    r = run_virtual_session(arm, "barge_in")
    s = compute(r.log, r.sink_stats, r.is_mock).summary()
    print(
        arm,
        "first_audio=", s["first_audio_ms"]["median"],
        "stop=", s["barge_in"]["stop_ms_median"],
        "diverge=", s["grounding"]["total_divergence_chars"],
    )
    print("  history[1]:", repr(r.state.entries[1].text))
```

```text
duplex-fast first_audio= 630.0 stop= 120.0 diverge= 0
  history[1]: 'The first is ravioli with'
duplex-fast-naive-state first_audio= 630.0 stop= 120.0 diverge= 49
  history[1]: 'The first is ravioli with sage butter, and the second is mushroom risotto.'
```

Every latency and barge-in number is identical (`630.0 ms`, `120.0 ms`), and
both arms emitted the exact same 25 characters to the user. Yet the naive arm's
conversation history claims it already recommended *"mushroom risotto"*. On the
next turn, any LLM conditioned on that history will presuppose the user heard
it.

---

## Why the DAC hardware buffer matters

A real audio driver always has frames already committed to the hardware output
buffer that cannot be recalled when `flush()` is called. `PlaybackSink` models
this explicitly via `hw_buffer_frames` (each frame is 20 ms):

```python
from fdx.runner import run_virtual_session
from fdx.metrics import compute

for hw in (0, 1, 3):
    r = run_virtual_session("duplex-fast", "barge_in", hw_buffer_frames=hw)
    t1 = compute(r.log, r.sink_stats, r.is_mock).turns[0]
    print(
        f"hw_frames={hw} ({hw*20}ms): stop={t1.stop_ms:.0f}ms  "
        f"spoken_chars={t1.spoken_chars}  text={r.state.entries[1].text!r}"
    )
```

```text
hw_frames=0 (0ms): stop=120ms  spoken_chars=25  text='The first is ravioli with'
hw_frames=1 (20ms): stop=120ms  spoken_chars=25  text='The first is ravioli with'
hw_frames=3 (60ms): stop=160ms  spoken_chars=25  text='The first is ravioli with'
```

With a 3-frame (60 ms) hardware buffer, stop latency rises from `120 ms` to
`160 ms` because the committed frames drain before `SINK_LAST_FRAME` fires.
`FlushPoint.spoken_char_end` looks ahead to the last *committed* frame rather
than the last *played* frame, so the spoken prefix never truncates audio the
user actually hears while the buffer drains.

You can pass the same knob on the CLI:

```bash
python -m fdx play --arm duplex-fast --dialogue barge_in --hw-frames 3
```

**Next:** [03 · Reading the event log](event-log.md)
