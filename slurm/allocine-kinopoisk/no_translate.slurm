#!/usr/bin/env bash
#SBATCH -J hmm-ak-no-trans
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -p batch
#SBATCH -t 3-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=outputs/allocine-kinopoisk/slurm-%j.out
#SBATCH --error=outputs/allocine-kinopoisk/slurm-%j.err

set -euo pipefail
PROJECT_DIR="/public/home/robertchen/tlx20254227039/UIL/HMM"
DATASET_NAME="allocine-kinopoisk"
CONFIG="configs/allocine-kinopoisk/no_translate.yaml"
OUTPUT_DIR="outputs/allocine-kinopoisk/no_translate"

cd "${PROJECT_DIR}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export TMPDIR="${PROJECT_DIR}/outputs/${DATASET_NAME}" TEMP="${PROJECT_DIR}/outputs/${DATASET_NAME}" TMP="${PROJECT_DIR}/outputs/${DATASET_NAME}"
export HF_HOME="${PROJECT_DIR}/outputs/${DATASET_NAME}/cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="${PROJECT_DIR}/outputs/${DATASET_NAME}/cache/torch" TRITON_CACHE_DIR="${PROJECT_DIR}/outputs/${DATASET_NAME}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${PROJECT_DIR}/outputs/${DATASET_NAME}/cache/torchinductor" MPLCONFIGDIR="${PROJECT_DIR}/outputs/${DATASET_NAME}/cache/matplotlib"

source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(), 'CUDA不可用'; print(torch.__version__, torch.cuda.get_device_name(0))"

python src/encode.py --config "${CONFIG}" --validate-only --device cuda
python src/encode.py --config "${CONFIG}" --device cuda
python src/train.py --config "${CONFIG}" --device cuda
python src/evaluate.py --config "${CONFIG}" --checkpoint "${OUTPUT_DIR}/checkpoint/best_model.pt" --device cuda
