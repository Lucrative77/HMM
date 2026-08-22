#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/bert&clip.yaml}"
DATASET_ROOT="${2:-../Dataset}"
RUN_ID="${3:-}"

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("当前 shell 看不到 CUDA，请先通过 Slurm 申请 GPU")
print("GPU:", torch.cuda.get_device_name(0))
PY

TRAIN_ARGS=(
  --config "${CONFIG}"
  --dataset-root "${DATASET_ROOT}"
  --device cuda
)
if [[ -n "${RUN_ID}" ]]; then
  TRAIN_ARGS+=(--run-id "${RUN_ID}")
fi

python -u scripts/train_hmm.py "${TRAIN_ARGS[@]}"
