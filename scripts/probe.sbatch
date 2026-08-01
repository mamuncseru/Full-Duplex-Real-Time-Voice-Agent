#!/bin/bash
#SBATCH --job-name=fdx-probe
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/probe-%j.log
#
# Phase 0f falsification probe.
#
# Times each component's *time to first output* in isolation and adds up the
# serial floor. If the optimistic sum already exceeds ~1 s, sub-second is
# unreachable with these model choices and they change before any pipeline is
# built around them.
#
#   sbatch scripts/probe.sbatch [--whisper small.en] [--llm Qwen/Qwen2.5-0.5B-Instruct]

set -euo pipefail

# Slurm copies the batch script into its spool directory before running it, so
# $BASH_SOURCE does NOT point into the repo here. SLURM_SUBMIT_DIR is the
# directory sbatch was invoked from, which is the repo root.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ ! -d "$REPO/src/fdx" ]; then
    echo "FATAL: $REPO does not look like the repo root (no src/fdx)" >&2
    exit 1
fi
cd "$REPO"

# The real STT/TTS stack lives in a venv that inherits the shared conda env's
# torch rather than duplicating 2.5 GB of it.
PY="$REPO/.venv/bin/python"
if [ ! -x "$PY" ]; then
    echo "FATAL: no venv at $REPO/.venv -- see ROADMAP Phase 0f" >&2
    exit 1
fi

export PYTHONPATH="$REPO/src"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
# The GPU nodes have no DNS -- huggingface.co resolves from the login node and
# not from here. Every model must be pre-fetched first:
#   .venv/bin/python -c "from faster_whisper import WhisperModel; \
#       WhisperModel('base.en', device='cpu', download_root='models/whisper')"
#
# HF_HUB_OFFLINE is deliberately NOT set. On transformers 4.57 / hub 0.36 it
# makes from_pretrained raise OfflineModeIsEnabled against a fully populated
# cache, because it consults model_info() before looking locally. The probe
# instead resolves each repo id to an absolute snapshot path
# (probe_floors.local_snapshot), which is the only route that stays offline.

echo "node=$(hostname)  job=${SLURM_JOB_ID:-none}  $(date)"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# -u so per-utterance progress reaches the log live; without it stdout is
# block-buffered to the file and the run looks hung for its whole duration.
"$PY" -u scripts/probe_floors.py \
    --device cuda \
    --whisper "${WHISPER:-base.en}" \
    --whisper-dir "$REPO/models/whisper" \
    --llm "${LLM:-Qwen/Qwen2.5-1.5B-Instruct}" \
    --endpoint-ms "${ENDPOINT_MS:-250}" \
    --out "bench/floors-${SLURM_JOB_ID:-local}.json" \
    "$@"

echo "done $(date)"
