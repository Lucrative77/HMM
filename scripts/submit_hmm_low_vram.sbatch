#!/usr/bin/env bash
#SBATCH -J hmm-low-vram
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -p batch
#SBATCH --gres=gpu:1
#SBATCH -o outputs/slurm-low-vram-%j.out
#SBATCH -e outputs/slurm-low-vram-%j.err

set -euo pipefail
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl
cd /public/home/robertchen/tlx20254227039/UIL/HMM
nvidia-smi
bash scripts/run_strict.sh configs/hmm_low_vram.yaml ../Dataset