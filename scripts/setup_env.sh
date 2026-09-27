#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/public/home/robertchen/tlx20254227039/UIL/HMM"
ENV_NAME="tlx-bl2"
CONDA_SH="/public/home/robertchen/anaconda3/etc/profile.d/conda.sh"

if [[ ! -f "${CONDA_SH}" ]]; then
  echo "未找到 conda 初始化脚本：${CONDA_SH}" >&2
  exit 1
fi

source "${CONDA_SH}"
cd "${PROJECT_DIR}"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "复用已有 conda 环境：${ENV_NAME}"
else
  echo "创建 conda 环境：${ENV_NAME}"
  conda create -n "${ENV_NAME}" python=3.10 -y
fi

conda activate "${ENV_NAME}"
python -m pip install --upgrade pip setuptools wheel \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --only-binary=:all: \
  numpy==1.26.4 Pillow==11.0.0 \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --only-binary=:all: \
  torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121 \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --dry-run --only-binary=:all: -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --only-binary=:all: -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install -e .
python -m pip check
python - <<'PY'
import sys
import torch
print("python", sys.version)
print("torch", torch.__version__)
print("cuda_build", torch.version.cuda)
PY

echo "环境配置完成：${ENV_NAME}"
