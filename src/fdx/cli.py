"""fdx — play | run | arms | dialogues

    python -m fdx play --arm duplex-fast --dialogue barge_in
    python -m fdx play --arm duplex-fast-naive-state --dialogue grounding --real
    python -m fdx run  --dialogue barge_in          # every arm, side by side
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .clock import RealClock, VirtualClock, run_virtual
from .dialogues import DEV_DIALOGUES
from .events import EventLog
from .metrics import compute
from .orchestrator.policy import ARMS, HEADLINE_ARMS
from .runner import run_session
from .timeline import LEGEND, render_session, supports_color
import asyncio


def _run(arm: str, dialogue: str, real: bool, hw_frames: int):
    policy = ARMS[arm]
    dlg = DEV_DIALOGUES[dialogue]
    clock = RealClock() if real else VirtualClock()
    log = EventLog(clock, session_id=f"{arm}:{dialogue}")
    coro = run_session(clock, policy, dlg, log=log, hw_buffer_frames=hw_frames)
    result = asyncio.run(coro) if real else run_virtual(coro)
    return result, compute(result.log, result.sink_stats, result.is_mock)


def cmd_play(args) -> int:
    color = not args.no_color and supports_color()
    result, metrics = _run(args.arm, args.dialogue, args.real, args.hw_frames)
    print()
    print(render_session(result.log, metrics, width=args.width, color=color))
    print()
    print(LEGEND)
    print()
    print("conversation state the agent will reason from next turn:")
    for line in result.state.transcript().splitlines():
        print("   ", line)
    if args.out:
        path = result.log.write_jsonl(args.out)
        print(f"\nevents -> {path}")
    return 0


def cmd_run(args) -> int:
    rows = []
    arms = args.arms.split(",") if args.arms else HEADLINE_ARMS + ["oracle"]
    for arm in arms:
        result, m = _run(arm, args.dialogue, args.real, args.hw_frames)
        s = m.summary()
        rows.append(
            {
                "arm": arm,
                "turns": s["turns"],
                "first_audio_ms": s["first_audio_ms"]["median"],
                "stop_ms": s["barge_in"]["stop_ms_median"],
                "interrupted": s["barge_in"]["interrupted_turns"],
                "false_barge": s["barge_in"]["false"],
                "missed_barge": s["barge_in"]["missed"],
                "divergence": s["grounding"]["total_divergence_chars"],
                "wasted_ms": s["waste"]["audio_ms"],
                "unanswered": s["unanswered_utterances"],
            }
        )

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    cols = [
        ("arm", 24, "{arm}"),
        ("turns", 6, "{turns}"),
        ("1st audio", 10, "{first_audio_ms}"),
        ("stop", 7, "{stop_ms}"),
        ("intr", 5, "{interrupted}"),
        ("false", 6, "{false_barge}"),
        ("miss", 5, "{missed_barge}"),
        ("diverge", 8, "{divergence}"),
        ("wasted", 8, "{wasted_ms}"),
        ("unansw", 7, "{unanswered}"),
    ]
    print(f"\ndialogue: {args.dialogue}   clock: {'real' if args.real else 'virtual'}\n")
    print("  " + "".join(h.ljust(w) for h, w, _ in cols))
    print("  " + "-" * sum(w for _, w, _ in cols))
    for r in rows:
        print("  " + "".join(f.format(**r).ljust(w) for _, w, f in cols))
    print(
        "\n  1st audio = user's true speech offset -> first audio out (ms, median)"
        "\n  stop      = true barge-in onset -> last audio out (ms, median)"
        "\n  diverge   = characters in history the user never heard"
        "\n  unansw    = user utterances that never got a reply\n"
    )
    return 0


def cmd_arms(args) -> int:
    for name, p in ARMS.items():
        print(f"{name}")
        print(f"   full_duplex={p.full_duplex}  endpoint={p.endpoint_silence_ms:.0f}ms  "
              f"llm_start={p.llm_start}  tts_commit={p.tts_commit}")
        print(f"   barge_in_confirm={p.barge_in_confirm_ms}ms  state={p.state_policy.value}")
    return 0


def cmd_dialogues(args) -> int:
    for name, d in DEV_DIALOGUES.items():
        print(f"{name}  ({len(d.turns)} turns, split={d.split})")
        for t in d.turns:
            cue = f"{t.cue.anchor.value}+{t.cue.delay_ms:.0f}ms"
            print(f"   [{t.kind.value:12s}] {cue:24s} “{t.text}”")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fdx")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--dialogue", default="barge_in", choices=sorted(DEV_DIALOGUES))
        p.add_argument("--real", action="store_true",
                       help="wall clock: slower, jittery, the only reportable mode")
        p.add_argument("--hw-frames", type=int, default=1,
                       help="uncancellable output buffer, in 20ms frames")

    p = sub.add_parser("play", help="render one session's turn timelines")
    common(p)
    p.add_argument("--arm", default="duplex-fast", choices=sorted(ARMS))
    p.add_argument("--width", type=int, default=72)
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--out", help="write the event log as JSONL")
    p.set_defaults(fn=cmd_play)

    p = sub.add_parser("run", help="compare arms on one dialogue")
    common(p)
    p.add_argument("--arms", help="comma-separated; default is all")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("arms", help="list the arms and their knobs")
    p.set_defaults(fn=cmd_arms)

    p = sub.add_parser("dialogues", help="list the dev dialogues")
    p.set_defaults(fn=cmd_dialogues)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
