# Roadmap

The project is built in phases, and each phase's findings and defects are
recorded before the next begins. The full living plan is
[`ROADMAP.md`](https://github.com/mamuncseru/Full-Duplex-Real-Time-Voice-Agent/blob/main/ROADMAP.md)
in the repository.

| Phase | What | Status |
| --- | --- | --- |
| 0 | Measurement substrate: `Clock` (real + virtual), `EventLog`, 20 ms `AudioBus`, `PlaybackSink` with hardware buffer | ✅ Done |
| 0f | Real-model falsification probe: Whisper `base.en`, `Qwen2.5-1.5B-Instruct`, Piper on one A40 (`bench/floors.json`) | ✅ Done |
| 1 | Calibrated mock STT/LLM/TTS, scripted interlocutor (`SimUser`), `half-duplex` floor arm | ✅ Done |
| 2 | Full-duplex concurrent loop, `EnergyVAD`, LLM → TTS → sink cancellation, spoken-prefix contract & naive-state ablation | ✅ Done |
| 3 | Live ASCII swimlane renderer (`fdx play`) and multi-arm comparison CLI (`fdx run`) | ✅ Done |
| 4 | Real streaming backends (`faster-whisper`, cancellable `Qwen2.5`, per-clause Piper) behind Phase 1 interfaces | ⏳ Not started |
| 5 | Semantic endpointing and backchannel discrimination (eliminating false stops on `"mhm"`) | ⏳ Not started |
| 6 | Seeded dialogue suite (`suite` + adversarial `stress` splits), rendered audio fixtures, exact grounding graders (`grade.py`) | ⏳ Not started |
| 7 | Full experiment: all arms × both splits × 5 real-clock repetitions, mock and real backends | ⏳ Not started |
| 8 | Analysis & report: latency/grounding frontier, stage decomposition, bootstrap CIs, p95 tail latency, first-turn vs. steady state | ⏳ Not started |

## Defects found and pinned in tests

Building the substrate and duplex loop surfaced six concrete bugs that would
have silently corrupted reported numbers if left unpinned:

1. **Hardware buffer belonged in the spoken prefix (Phase 0).** Truncating at
   the last *played* frame ignored frames already committed to the DAC buffer,
   which cannot be recalled and are still heard. `PlaybackSink.flush()` now
   looks ahead to the last *committed* frame.
2. **Missed ticks must abandon deadlines, not fire late (Phase 0).** Re-anchoring
   to `now - period` left subsequent deadlines in the past and poisoned every
   later latency statistic. `Deadlines.tick()` now re-anchors to the first grid
   instant strictly after `now` and counts abandoned ticks as skips.
3. **Turn numbering lagged behind the endpoint (Phases 1–3).** Advancing the
   turn counter at `TURN_START` filed `ENDPOINT_DECIDED` and `ASR_FINAL` under
   the previous turn, producing negative first-audio latency. Turns now start
   at the endpoint decision.
4. **The agent interrupted itself (Phases 1–3).** When an endpoint fires, the
   VAD is still in its hangover window (`is_speech=True`), so short barge-in
   windows cancelled the reply before a word was spoken. Barge-in now requires
   a speech run that *began* after the reply started.
5. **Self-interruption deadlocked the session (Phases 1–3).** Cancellation
   arriving before `_respond`'s `try/finally` never signalled `agent_reply_end`,
   leaving `SimUser` waiting forever.
6. **The microphone stopped with the script (Phases 1–3).** Stopping the uplink
   after the last utterance prevented the endpoint silence threshold from
   elapsing. `SimUser` now emits silence indefinitely and `Session` owns
   termination.

## Architectural constraint discovered

**The VAD hangover is a hard floor under every arm.** Silence is not
observable until `vad_hangover_frames` (default 6 frames = 120 ms) expires.
Setting `endpoint_silence_ms` below ~120 ms stops moving first-audio latency —
which is why `oracle` bypasses the detector rather than setting the threshold
to zero, and why Phase 5's sweep must consider hangover alongside endpoint
silence.
