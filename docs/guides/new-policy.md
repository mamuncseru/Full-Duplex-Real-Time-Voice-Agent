# Adding a policy arm

Every arm in `fdx` is a frozen `Policy` dataclass in
`src/fdx/orchestrator/policy.py`, not a separate orchestrator subclass. Keeping
all arms on one code path guarantees that differences between two arms come
from their policy knobs and nothing else.

## Inspecting existing knobs

List the built-in arms and their settings:

```bash
python -m fdx arms
```

The `Policy` fields control every trade-off in the loop:

| Field | Default | Effect |
| --- | --- | --- |
| `full_duplex` | `True` | `False` disables listening during playback (`half-duplex`) |
| `endpoint_silence_ms` | `700.0` | Silence duration before ending the user's turn (primary sweep axis) |
| `oracle_endpoint` | `False` | Bypass VAD/endpointer and use ground-truth speech offset (ceiling only) |
| `llm_start` | `"final"` | `"final"` waits for settled ASR; `"stable_partial"` speculates early |
| `tts_commit` | `"sentence"` | `"whole"`, `"sentence"`, or `"clause"` granularity for `split_clauses()` |
| `barge_in_confirm_ms` | `300.0` | Sustained speech required to cancel playback |
| `backchannel_max_ms` | `0.0` | Threshold below which short utterances are ignored (`0` disables) |
| `state_policy` | `StatePolicy.SPOKEN_PREFIX` | `SPOKEN_PREFIX`, `FULL_GENERATION`, or `DROP` |
| `vad_threshold_dbfs` | `-45.0` | Energy threshold for `EnergyVAD` |
| `vad_onset_frames` | `2` | Consecutive active 20 ms frames to declare speech onset (40 ms) |
| `vad_hangover_frames` | `6` | Consecutive quiet 20 ms frames before silence starts (120 ms floor) |

## Creating a one-off variant

Use `Policy.with_()` to clone an existing arm and change a single field:

```python
from fdx.orchestrator.policy import DUPLEX_FAST
from fdx.runner import run_virtual_session
from fdx.state import StatePolicy

drop_arm = DUPLEX_FAST.with_(
    name="duplex-fast-drop-state",
    state_policy=StatePolicy.DROP,
)
result = run_virtual_session(drop_arm, "barge_in")
print(result.state.transcript())
```

## Registering a permanent arm in the CLI

1. Define the `Policy` constant in `src/fdx/orchestrator/policy.py`.
2. Add it to `ARMS` (and to `HEADLINE_ARMS` if it is not a ceiling/oracle arm).
3. It immediately becomes available to `python -m fdx play --arm <name>` and
   `python -m fdx run`.
4. Run `pytest` to verify all contract tests still pass.
