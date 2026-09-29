#!/usr/bin/env bash
#SBATCH --job-name=hmm-ak-mbert-mclip
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --chdir=/public/home/robertchen/tlx20254227039/UIL/HMM
#SBATCH --output=/public/home/robertchen/tlx20254227039/UIL/HMM/slurm/%x-%j.out

set -euo pipefail

PROJECT_DIR="/public/home/robertchen/tlx20254227039/UIL/HMM"
CONDA_SH="/public/home/robertchen/anaconda3/etc/profile.d/conda.sh"
CONFIG="configs/allocine-kinopoisk/bert-base-multilingual-cased&m-clip.yaml"

source "${CONDA_SH}"
conda activate tlx-bl2
cd "${PROJECT_DIR}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

nvidia-smi
python scripts/inspect_data.py --config "${CONFIG}"
python scripts/encode_features.py --config "${CONFIG}" --device cuda
bash scripts/run_hmm.sh "${CONFIG}"
