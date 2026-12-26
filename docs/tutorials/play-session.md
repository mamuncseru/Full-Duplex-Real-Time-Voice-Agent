# 01 · Play a duplex session

**Goal:** render a full-duplex conversation on a shared millisecond grid, read
the five swimlanes, and compare all five arms on a mid-sentence barge-in.

---

## Render one session with `fdx play`

```bash
python -m fdx play --arm duplex-fast --dialogue barge_in --no-color
```

```text
turn 1 (interrupted)  “what should i cook tonight”
  user |███████████████████████▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁██████████████████|
  stt  |░·░··░·░··░·░··░·░··░·░░░░P░░░░░░░░░░░░░░░░░░░░░░░░░░░░·░·░··░·░··░··░·░|
  llm  |                           ▸tttttttttttttttt                            |
  tts  |                                  ▸▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓×                |
  out  |                                  ♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪╳               |
       0-----------------------------------------------------------------4340ms
       first audio 760ms ✓  (endpoint 240 + asr 23 + llm 66 + tts 400 + sink 31)  | detect 100ms, stop 120ms, heard 25/74 chars, discarded 2480ms audio

turn 2  “no i don't want pasta”
  user |███████████████████▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁|
  stt  |░·░·░··░·░··░·░··░░░░░P░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░|
  llm  |                       ▸ttttttttttttttt                                 |
  tts  |                          ▸▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓|
  out  |                          ♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪♪|
       0-----------------------------------------------------------------4260ms
       first audio 500ms ✓  (endpoint 240 + asr 23 + llm 66 + tts 143 + sink 28)
```

Vertical alignment means simultaneity. On turn 1:

- `user` speaks (`█`), pauses (`▁`), and starts speaking again 900 ms after the
  agent's first audio frame.
- `stt` emits partials (`·`) while buffering (`░`) and finalises (`P`) once the
  endpoint fires.
- `llm` starts (`▸`) and finishes generating all tokens (`t`) *long before* the
  user barges in — because Qwen outruns speech by >10×.
- `tts` is still synthesising ahead (`▓`) when cancellation arrives (`×`), and
  `out` cuts off (`╳`) after the 1-frame hardware buffer drains.

At the bottom of the output, `fdx play` prints the conversation state the agent
will feed to the LLM on the next turn:

```text
conversation state the agent will reason from next turn:
    user: what should i cook tonight
    assistant: The first is ravioli with [interrupted]
    user: no i don't want pasta
    assistant: Got it, no pasta. How about a roast chicken instead?
```

## Run the same session from Python

`fdx.runner.run_virtual_session` uses the exact same session factory as the CLI
and the test suite:

```python
from fdx.runner import run_virtual_session
from fdx.metrics import compute

res = run_virtual_session("duplex-fast", "barge_in")
m = compute(res.log, res.sink_stats, res.is_mock)
for t in m.turns:
    print(
        f"turn {t.turn}: first_audio={t.first_audio_ms:.0f}ms  "
        f"interrupted={t.interrupted}  stop={t.stop_ms}  "
        f"heard={t.spoken_chars}/{t.generated_chars}  diverge={t.divergence_chars}"
    )
```

```text
turn 1: first_audio=760ms  interrupted=True  stop=119.99999999999744  heard=25/74  diverge=0
turn 2: first_audio=500ms  interrupted=False  stop=None  heard=52/52  diverge=0
```

## Compare all arms side by side

```bash
python -m fdx run --dialogue barge_in
```

```text
dialogue: barge_in   clock: virtual

  arm                     turns 1st audio stop   intr false miss diverge wasted  unansw
  --------------------------------------------------------------------------------------
  half-duplex             1     1460.0    None   0    0     1    0       0.0     1
  duplex-conservative     2     1220.0    300.0  1    0     0    0       2440.0  0
  duplex-fast             2     630.0     120.0  1    0     0    0       2480.0  0
  duplex-fast-naive-state 2     630.0     120.0  1    0     0    49      2480.0  0
  oracle                  2     390.0     40.0   1    0     0    0       2320.0  0
```

Try `--dialogue backchannel` next to see `duplex-fast` falsely interrupt on
`"mhm"` while `duplex-conservative` ignores it.

**Next:** [02 · The spoken-prefix contract](spoken-prefix.md)
