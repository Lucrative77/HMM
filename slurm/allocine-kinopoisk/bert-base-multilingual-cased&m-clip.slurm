#!/usr/bin/env bash
#SBATCH -J hmm-ak-mbert-mclip
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -p batch
#SBATCH -t 3-00:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /dev/null
#SBATCH -e /dev/null

set -euo pipefail

PROJECT_DIR="/public/home/robertchen/tlx20254227039/UIL/HMM"
CONDA_SH="/public/home/robertchen/anaconda3/etc/profile.d/conda.sh"
CONFIG="configs/allocine-kinopoisk/bert-base-multilingual-cased&m-clip.yaml"
OUTPUT_ROOT="outputs/allocine-kinopoisk/bert-base-multilingual-cased&m-clip"

cd "${PROJECT_DIR}"
mkdir -p "${OUTPUT_ROOT}/checkpoint" "${OUTPUT_ROOT}/results" "${OUTPUT_ROOT}/logs"
JOB_LOG="${OUTPUT_ROOT}/logs/slurm-${SLURM_JOB_ID:-manual}.log"
exec > >(tee -a "${JOB_LOG}") 2>&1

stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$1"; }
trap 'code=$?; printf "\n[%s] 作业结束，退出码=%s\n" "$(date "+%F %T")" "${code}"' EXIT

stage "激活 tlx-bl2 并检查 GPU"
source "${CONDA_SH}"
conda activate tlx-bl2
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
hostname
nvidia-smi
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable")
assert torch.cuda.is_available()
PY

stage "只读检查数据"
python -u scripts/inspect_data.py --config "${CONFIG}" --skip-image-decode
stage "保留文本和图片缓存，只重编码完整视频"
python -u scripts/reencode_video.py --config "${CONFIG}" --device cuda
stage "训练、验证并测试"
bash scripts/run_hmm.sh "${CONFIG}"
stage "实验完成：${OUTPUT_ROOT}"
