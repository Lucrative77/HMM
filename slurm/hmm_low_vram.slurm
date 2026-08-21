#!/bin/bash
#SBATCH -J hmm-lowvram
#SBATCH -o /public/home/robertchen/tlx20254227039/UIL/HMM/logs/hmm_low_vram_%j.out
#SBATCH -e /public/home/robertchen/tlx20254227039/UIL/HMM/logs/hmm_low_vram_%j.err
#SBATCH -t 3-00:00:00
#SBATCH --mem=90G
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -p batch
#SBATCH --gres=gpu:1

set -euo pipefail

PROJECT_ROOT=/public/home/robertchen/tlx20254227039/UIL/HMM
DATASET_ROOT=/public/home/robertchen/tlx20254227039/UIL/Dataset
CONFIG=${HMM_CONFIG:-configs/hmm_low_vram.yaml}
RUN_PREFIX=${HMM_RUN_PREFIX:-hmm_low_vram}

cd "$PROJECT_ROOT"
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

test -s results/data_audit/data_integrity_report.json
nvidia-smi
python -c 'import torch; print("torch", torch.__version__); print("cuda_available", torch.cuda.is_available()); print("gpu", torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
python scripts/preprocess_graph.py --config "$CONFIG" --dataset-root "$DATASET_ROOT" --output "results/graph_report_${SLURM_JOB_ID}.json"
python scripts/train_node2vec.py --config "$CONFIG" --dataset-root "$DATASET_ROOT"

TRAIN_ARGS=(
  --config "$CONFIG"
  --dataset-root "$DATASET_ROOT"
  --run-id "${RUN_PREFIX}_${SLURM_JOB_ID}"
  --device cuda
)
if [[ -n "${HMM_EPOCHS:-}" ]]; then
  TRAIN_ARGS+=(--epochs "$HMM_EPOCHS")
fi
if [[ -n "${HMM_BATCH_SIZE:-}" ]]; then
  TRAIN_ARGS+=(--batch-size "$HMM_BATCH_SIZE")
fi
python scripts/train_hmm.py "${TRAIN_ARGS[@]}"