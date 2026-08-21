#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CONFIG="${1:-configs/hmm_strict.yaml}"
DATASET_ROOT="${2:-../Dataset}"

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("当前 shell 看不到 CUDA，请先申请 GPU")
print("GPU:", torch.cuda.get_device_name(0))
PY

python -u scripts/train_hmm.py \
  --config "${CONFIG}" \
  --dataset-root "${DATASET_ROOT}"