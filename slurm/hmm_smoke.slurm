#!/bin/bash
#SBATCH -J hmm-smoke
#SBATCH -o /public/home/robertchen/tlx20254227039/UIL/HMM/logs/hmm_smoke_%j.out
#SBATCH -e /public/home/robertchen/tlx20254227039/UIL/HMM/logs/hmm_smoke_%j.err
#SBATCH -t 00:30:00
#SBATCH --mem=24G
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -p batch
#SBATCH --gres=gpu:1

set -euo pipefail

PROJECT_ROOT=/public/home/robertchen/tlx20254227039/UIL/HMM
cd "$PROJECT_ROOT"
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

nvidia-smi
python -c 'import torch; print("torch", torch.__version__); print("cuda_available", torch.cuda.is_available()); print("gpu", torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
python -m compileall -q src scripts tests
python -m pytest -q
python scripts/run_smoke.py --device cuda --run-id "synthetic_smoke_gpu_${SLURM_JOB_ID}"