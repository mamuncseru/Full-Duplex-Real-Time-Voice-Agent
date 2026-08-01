#!/usr/bin/env python
"""Phase 0f — the falsification probe.

The measurement that can kill the sub-second target before any pipeline is
built around it. Each component is timed *in isolation*, on the box the
experiment will run on, for the one number that matters in a streaming system:
**time to first output**, not throughput.

The budget being tested, measured from the moment the user stops speaking:

    endpoint silence  +  STT final decode  +  LLM first token  +  TTS first audio

If the serial sum of those floors exceeds ~1 s, then sub-second is unreachable
with these model choices and the choices change now rather than after four
phases of work have been built on top of them.

Two honesty rules, both of which flatter the result if broken:

* **Cold and warm are reported separately.** First-call latency includes CUDA
  kernel autotuning and lazy weight paging and is 10-50x the steady state. A
  deployed agent is warm; a benchmark that reports only the warm number without
  saying so is hiding a real user-visible cost on the first turn.
* **The user's audio is synthesised, then transcribed.** Whisper never sees the
  reference text. Feeding it clean TTS audio makes the ASR job easier than real
  speech, which is stated as a limitation rather than smoothed over.

Usage:
    python scripts/probe_floors.py --device cuda --out bench/floors.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Realistic first turns for a voice assistant: short, spoken, and varied enough
# that the LLM cannot answer them all from one cached prefix.
UTTERANCES = [
    "what's the weather in philadelphia tomorrow",
    "remind me to call the dentist at four thirty",
    "how long does it take to get to the airport right now",
    "what was that restaurant you mentioned on friday",
    "set a timer for twelve minutes please",
]

SYSTEM = (
    "You are a voice assistant. Reply in one or two short spoken sentences. "
    "Never use lists, markdown, or emoji."
)


@dataclass
class Stat:
    """Latency samples in milliseconds, reported the way a voice agent is judged."""

    name: str
    unit: str = "ms"
    cold: float | None = None
    samples: list[float] = field(default_factory=list)

    def add(self, seconds: float) -> None:
        self.samples.append(seconds * 1000.0)

    @property
    def median(self) -> float:
        return statistics.median(self.samples) if self.samples else float("nan")

    @property
    def p95(self) -> float:
        if not self.samples:
            return float("nan")
        s = sorted(self.samples)
        return s[int(0.95 * (len(s) - 1))]

    def summary(self) -> dict:
        return {
            "name": self.name,
            "unit": self.unit,
            "cold_ms": round(self.cold, 2) if self.cold is not None else None,
            "n": len(self.samples),
            "median_ms": round(self.median, 2),
            "p95_ms": round(self.p95, 2),
            "max_ms": round(max(self.samples), 2) if self.samples else None,
        }


def log(msg: str) -> None:
    print(msg, flush=True)


def local_snapshot(repo_id: str) -> str:
    """Resolve a repo id to a cached directory without touching the network.

    The GPU nodes have no DNS, and neither obvious way of saying "use the cache"
    actually works on transformers 4.57 / huggingface_hub 0.36:

    * ``HF_HUB_OFFLINE=1`` makes ``from_pretrained`` raise
      ``OfflineModeIsEnabled`` against a fully populated cache -- it routes
      through ``model_info()`` before it ever looks locally.
    * ``local_files_only=True`` *still* issues a request to
      ``/api/models/<repo>``, verified by pointing ``HF_ENDPOINT`` at an
      unresolvable host and watching it fail.

    Passing an absolute directory is the one path that never contacts the hub,
    so the repo id is resolved here first. If this raises, the model has not
    been pre-fetched from the login node.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, local_files_only=True)


# -- TTS ----------------------------------------------------------------------


def probe_tts(voice_path: Path, texts: list[str]) -> tuple[dict, dict[str, np.ndarray]]:
    """Time to the first audio chunk, and the real-time factor after it.

    Time-to-first-chunk is the only number that matters for the latency budget.
    The real-time factor matters separately: if synthesis is slower than
    playback the sink starves mid-sentence, which is an under-run, not a
    latency problem.
    """
    from piper import PiperVoice

    log(f"[tts] loading {voice_path.name}")
    t0 = time.perf_counter()
    voice = PiperVoice.load(str(voice_path))
    load_s = time.perf_counter() - t0

    ttfb = Stat("tts_time_to_first_chunk")
    rtf = Stat("tts_real_time_factor", unit="x")
    audio: dict[str, np.ndarray] = {}

    for i, text in enumerate(["warmup: hello there"] + texts):
        t0 = time.perf_counter()
        first_at: float | None = None
        chunks: list[np.ndarray] = []
        rate = 22050
        for chunk in voice.synthesize(text):
            if first_at is None:
                first_at = time.perf_counter() - t0
            arr = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)
            rate = chunk.sample_rate
            chunks.append(arr)
        total_s = time.perf_counter() - t0

        pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        dur_s = len(pcm) / rate

        if i == 0:
            ttfb.cold = (first_at or 0.0) * 1000.0
            continue
        ttfb.add(first_at or 0.0)
        rtf.samples.append(total_s / dur_s if dur_s else float("nan"))
        audio[text] = _resample_to_16k(pcm, rate)
        log(f"[tts] {first_at*1000:6.1f} ms to first chunk  ({dur_s:.2f}s audio)  {text[:40]}")

    return {
        "load_s": round(load_s, 3),
        "voice": voice_path.name,
        "time_to_first_chunk": ttfb.summary(),
        "real_time_factor": {
            "median": round(statistics.median(rtf.samples), 4) if rtf.samples else None,
            "note": "synthesis seconds per audio second; must stay well under 1.0",
        },
    }, audio


def _resample_to_16k(pcm: np.ndarray, rate: int) -> np.ndarray:
    """Linear resample to the 16 kHz the frame bus uses.

    Good enough for a latency probe; Phase 6 fixtures use a proper polyphase
    filter, because ASR accuracy there is a reported number and here it is not.
    """
    if rate == 16000 or len(pcm) == 0:
        return pcm.astype(np.int16)
    n_out = int(len(pcm) * 16000 / rate)
    x = np.linspace(0, len(pcm) - 1, n_out)
    return np.interp(x, np.arange(len(pcm)), pcm.astype(np.float32)).astype(np.int16)


# -- STT ----------------------------------------------------------------------


def probe_stt(
    model_size: str, device: str, audio: dict[str, np.ndarray], download_root: str | None
) -> dict:
    """Decode latency for a full utterance, and for the growing partial buffer.

    Two different costs. The *final* decode sits on the critical path between
    the user stopping and the LLM starting, so it enters the budget directly.
    The *partial* decode determines how often a streaming hypothesis can be
    refreshed, which is what an aggressive endpointer needs to see.
    """
    from faster_whisper import WhisperModel

    compute = "float16" if device == "cuda" else "int8"
    log(f"[stt] loading faster-whisper {model_size} on {device} ({compute})")
    t0 = time.perf_counter()
    # The GPU nodes have no DNS, so the model must already be in download_root;
    # it is pre-fetched from the login node. See scripts/probe.sbatch.
    model = WhisperModel(
        model_size, device=device, compute_type=compute, download_root=download_root
    )
    load_s = time.perf_counter() - t0

    def decode(pcm16: np.ndarray) -> tuple[float, str]:
        pcm = pcm16.astype(np.float32) / 32768.0
        t = time.perf_counter()
        segments, _ = model.transcribe(
            pcm,
            language="en",
            beam_size=1,
            without_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text = " ".join(s.text for s in segments).strip()  # generator: forces decode
        return time.perf_counter() - t, text

    final = Stat("stt_final_decode")
    partials: dict[str, Stat] = {
        "1.0s": Stat("stt_partial_1.0s"),
        "2.0s": Stat("stt_partial_2.0s"),
        "3.0s": Stat("stt_partial_3.0s"),
    }
    transcripts = []

    items = list(audio.items())
    if items:
        final.cold = decode(items[0][1])[0] * 1000.0  # cold pass, discarded

    for text, pcm in items:
        dt, hyp = decode(pcm)
        final.add(dt)
        transcripts.append({"reference": text, "hypothesis": hyp})
        log(f"[stt] {dt*1000:6.1f} ms  {len(pcm)/16000:.2f}s audio -> {hyp[:50]!r}")

        for label, secs in (("1.0s", 1.0), ("2.0s", 2.0), ("3.0s", 3.0)):
            n = int(secs * 16000)
            if len(pcm) >= n:
                partials[label].add(decode(pcm[:n])[0])

    rtfs = [
        (s / 1000.0) / (len(pcm) / 16000)
        for s, (_, pcm) in zip(final.samples, items)
        if len(pcm)
    ]

    return {
        "load_s": round(load_s, 3),
        "model": model_size,
        "device": device,
        "compute_type": compute,
        "final_decode": final.summary(),
        "partial_decode": {k: v.summary() for k, v in partials.items() if v.samples},
        "real_time_factor_median": round(statistics.median(rtfs), 4) if rtfs else None,
        "transcripts": transcripts,
    }


# -- LLM ----------------------------------------------------------------------


def probe_llm(model_id: str, device: str, prompts: list[str]) -> dict:
    """Time to first token, and the inter-token interval after it.

    Time-to-first-token is the budget item. The inter-token interval decides
    whether generation can keep the TTS fed: text has to arrive faster than
    speech consumes it, or the sink under-runs.
    """
    import torch
    from threading import Thread
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    path = local_snapshot(model_id)
    log(f"[llm] loading {model_id} on {device}")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.eval()
    load_s = time.perf_counter() - t0

    ttft = Stat("llm_time_to_first_token")
    iti = Stat("llm_inter_token_interval")
    replies = []

    def run(prompt: str) -> tuple[float, list[float], str]:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        t = time.perf_counter()
        thread = Thread(target=model.generate, kwargs=kwargs)
        thread.start()

        stamps, pieces = [], []
        for piece in streamer:
            if piece:
                stamps.append(time.perf_counter())
                pieces.append(piece)
        thread.join()
        first = (stamps[0] - t) if stamps else float("nan")
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        return first, gaps, "".join(pieces).strip()

    first, _, _ = run("hello")  # cold pass
    ttft.cold = first * 1000.0

    for prompt in prompts:
        first, gaps, reply = run(prompt)
        ttft.add(first)
        for g in gaps:
            iti.add(g)
        replies.append({"prompt": prompt, "reply": reply})
        log(f"[llm] {first*1000:6.1f} ms to first token -> {reply[:50]!r}")

    return {
        "load_s": round(load_s, 3),
        "model": model_id,
        "device": device,
        "time_to_first_token": ttft.summary(),
        "inter_token_interval": iti.summary(),
        "replies": replies,
    }


# -- the verdict --------------------------------------------------------------


def verdict(tts: dict, stt: dict, llm: dict, endpoint_ms: float) -> dict:
    """Add up the serial floor and compare it to the target.

    This is deliberately the *optimistic* floor: it assumes zero queueing, zero
    contention between the three models, and no scheduling delay. The real
    pipeline can only be slower. If the optimistic floor already misses, the
    target is unreachable and the model choices have to change.
    """
    stt_ms = stt["final_decode"]["median_ms"]
    llm_ms = llm["time_to_first_token"]["median_ms"]
    tts_ms = tts["time_to_first_chunk"]["median_ms"]
    total = endpoint_ms + stt_ms + llm_ms + tts_ms

    stt_p95 = stt["final_decode"]["p95_ms"]
    llm_p95 = llm["time_to_first_token"]["p95_ms"]
    tts_p95 = tts["time_to_first_chunk"]["p95_ms"]
    total_p95 = endpoint_ms + stt_p95 + llm_p95 + tts_p95

    return {
        "budget_ms": {
            "endpoint_silence": endpoint_ms,
            "stt_final_decode": stt_ms,
            "llm_first_token": llm_ms,
            "tts_first_chunk": tts_ms,
            "serial_total": round(total, 1),
            "serial_total_p95": round(total_p95, 1),
        },
        "target_ms": 1000.0,
        "headroom_ms": round(1000.0 - total, 1),
        "sub_second_reachable": bool(total < 1000.0),
        "sub_second_reachable_p95": bool(total_p95 < 1000.0),
        "note": (
            "Optimistic: assumes no queueing, no contention between the three "
            "models, and no scheduler delay. The measured pipeline can only be "
            "slower than this."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--whisper-dir", default=str(REPO / "models/whisper"),
                    help="pre-fetched CTranslate2 cache; compute nodes have no DNS")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--voice", default=str(REPO / "models/piper/en_US-lessac-medium.onnx"))
    ap.add_argument("--endpoint-ms", type=float, default=250.0,
                    help="silence the fastest arm waits before declaring the turn over")
    ap.add_argument("--out", default=str(REPO / "bench/floors.json"))
    ap.add_argument("--skip", default="", help="comma-separated: tts,stt,llm")
    args = ap.parse_args()

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    device = args.device
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            log("[warn] cuda requested but unavailable; falling back to cpu")
            device = "cpu"
        else:
            log(f"[env] {torch.cuda.get_device_name(0)}")

    result: dict = {
        "device": device,
        "python": sys.version.split()[0],
        "utterances": UTTERANCES,
    }

    tts, audio = probe_tts(Path(args.voice), UTTERANCES)
    result["tts"] = tts

    result["stt"] = (
        probe_stt(args.whisper, device, audio, args.whisper_dir)
        if "stt" not in skip
        else None
    )
    result["llm"] = probe_llm(args.llm, device, UTTERANCES) if "llm" not in skip else None

    if result["stt"] and result["llm"]:
        result["verdict"] = verdict(tts, result["stt"], result["llm"], args.endpoint_ms)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    log(f"\n[out] {out}")

    if v := result.get("verdict"):
        b = v["budget_ms"]
        log("\n" + "=" * 62)
        log("  SERIAL LATENCY FLOOR (optimistic; median)")
        log("=" * 62)
        for k in ("endpoint_silence", "stt_final_decode", "llm_first_token", "tts_first_chunk"):
            log(f"  {k:22s} {b[k]:8.1f} ms")
        log("-" * 62)
        log(f"  {'TOTAL':22s} {b['serial_total']:8.1f} ms   (p95 {b['serial_total_p95']:.1f} ms)")
        log(f"  {'target':22s} {1000.0:8.1f} ms")
        log(f"  {'headroom':22s} {v['headroom_ms']:8.1f} ms")
        log("=" * 62)
        log(f"  sub-second reachable: {v['sub_second_reachable']}"
            f"   (at p95: {v['sub_second_reachable_p95']})")
        log("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
