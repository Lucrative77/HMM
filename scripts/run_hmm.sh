#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/douban-imdb/bert&clip.yaml}"
DATASET_ROOT="${2:-}"
RUN_ID="${3:-}"

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("当前 shell 看不到 CUDA，请先通过 Slurm 申请 GPU")
print("GPU:", torch.cuda.get_device_name(0))
PY

TRAIN_ARGS=(
  --config "${CONFIG}"
  --device cuda
)
if [[ -n "${DATASET_ROOT}" ]]; then
  TRAIN_ARGS+=(--dataset-root "${DATASET_ROOT}")
fi
if [[ -n "${RUN_ID}" ]]; then
  TRAIN_ARGS+=(--run-id "${RUN_ID}")
fi

python -u scripts/train_hmm.py "${TRAIN_ARGS[@]}"
