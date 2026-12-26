# Running the GPU floor probe

The Phase 0f falsification probe (`scripts/probe_floors.py`) times Whisper
`base.en`, `Qwen2.5-1.5B-Instruct`, and Piper TTS in isolation for time to
first output, writing a JSON report like the committed `bench/floors.json`.

## Running locally on a GPU machine

Install the full dependency stack (`requirements.txt`), then run:

```bash
PYTHONPATH=src python scripts/probe_floors.py \
  --device cuda \
  --whisper base.en \
  --whisper-dir models/whisper \
  --llm Qwen/Qwen2.5-1.5B-Instruct \
  --endpoint-ms 250 \
  --out bench/floors-local.json
```

Useful flags:

- `--whisper` — Whisper model size (default `base.en`, e.g. `small.en`).
- `--llm` — Hugging Face model ID (e.g. `Qwen/Qwen2.5-0.5B-Instruct`,
  `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`).
- `--endpoint-ms` — endpoint silence threshold added to the serial floor
  (default `250`).
- `--out` — path for the JSON output.

## Running on a Slurm cluster

`scripts/probe.sbatch` is a site-specific wrapper written for the cluster this
project was developed on (`gpu` partition, `nedc_012`, 1× A40):

```bash
sbatch scripts/probe.sbatch
# or override models via CLI args / env vars:
sbatch scripts/probe.sbatch --whisper small.en --llm Qwen/Qwen2.5-0.5B-Instruct
```

Before submitting on a different cluster, adapt three site-specific lines in
`scripts/probe.sbatch`:

1. **`#SBATCH --partition`, `--nodelist`, and `--gres`** — replace with your
   cluster's partition and GPU spec, and remove `--nodelist` unless targeting a
   specific host.
2. **`PY="$REPO/.venv/bin/python"`** — point to your Python environment with
   CUDA-enabled PyTorch, `faster-whisper`, and `piper-tts`.
3. **Offline compute nodes** — on clusters whose GPU nodes have no DNS or
   outbound internet, pre-fetch models from a login node first:

    ```bash
    # Whisper (stored under models/whisper/, ignored by git)
    .venv/bin/python -c "from faster_whisper import WhisperModel; \
      WhisperModel('base.en', device='cpu', download_root='models/whisper')"

    # Qwen2.5 (stored in the standard HF cache)
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct
    ```

    Note that `scripts/probe_floors.py` resolves Hugging Face repo IDs to
    absolute local snapshot paths (`local_snapshot()`) instead of relying on
    `HF_HUB_OFFLINE=1`, which still attempts `/api/models/<repo>` lookups on
    `transformers 4.57` / `huggingface_hub 0.36`.

!!! warning "Do not commit model weights"
    `models/` and `*.onnx` / `*.safetensors` / `*.bin` / `*.pt` are ignored in
    `.gitignore`. Never track model weights or per-job logs (`bench/probe-*.log`,
    `bench/floors-*.json`) in git.
