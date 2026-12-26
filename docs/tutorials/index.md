# Tutorials

Four short walkthroughs covering the CLI, the spoken-prefix contract, the
single-clock event log, and the difference between virtual and real time. Every
tutorial runs on a laptop CPU in seconds with no GPU, network, or microphone.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Play a duplex session](play-session.md) | `fdx play`, `fdx run`, reading the ASCII swimlanes, and programmatic session runs | 10 min |
| 02 | [The spoken-prefix contract](spoken-prefix.md) | Reproducing the 49-char divergence ablation and the DAC hardware-buffer effect | 15 min |
| 03 | [Reading the event log](event-log.md) | Querying `EventLog` timestamps, verifying single-clock intervals, and JSONL replay | 10 min |
| 04 | [Virtual vs. real clock](clocks.md) | Sweeping `endpoint_silence_ms`, hitting the VAD hangover floor, and measuring wall-clock overhead | 15 min |

All commands assume you are at the repository root with `src/` on the path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```
