# HMM

## 项目结构

```text
UIL/
├── Dataset/                         # 原始数据集，只读
├── Models/                          # 预训练模型与模型清单
│   └── manifests/
│       ├── bert_clip.json
│       └── xlmr_mclip.json
└── HMM/
    ├── configs/
    │   ├── bert&clip.yaml
    │   └── xlm-r&m-clip.yaml
    ├── scripts/
    │   ├── setup_env.sh             # 创建环境并安装依赖
    │   ├── download_models.py       # 下载 BERT、CLIP、ResNet、ViViT
    │   ├── download_models_crosslingual.py
    │   ├── inspect_data.py          # 只读检查数据
    │   ├── encode_features.py       # 编码到 processed/
    │   ├── train_hmm.py             # 训练、验证和最终测试
    │   ├── evaluate_hmm.py          # 单独评估已有 checkpoint
    │   └── run_hmm.sh               # GPU 训练入口
    ├── src/
    │   ├── data/
    │   ├── evaluation/
    │   ├── features/
    │   ├── losses/
    │   ├── models/
    │   ├── training/
    │   └── utils/
    ├── processed/                   # 特征缓存与 Node2Vec，不进入 Git
    └── outputs/                     # checkpoint、结果和日志，不进入 Git
```

配置文件名包含 `&`，Shell 中必须引用，例如 `'configs/bert&clip.yaml'`。

## 服务器跑通步骤

### 1. 登录节点：创建环境

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
bash scripts/setup_env.sh
mkdir -p ../Models/manifests processed outputs
```

脚本创建并使用独立环境 `hmm-uil`，不会修改 `base`、系统 CUDA 或驱动。

### 2. 登录节点：下载模型

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate hmm-uil

export http_proxy=http://127.0.0.1:10808
export https_proxy=http://127.0.0.1:10808
export HF_HOME=/public/home/robertchen/tlx20254227039/UIL/Models/huggingface
export TRANSFORMERS_CACHE=/public/home/robertchen/tlx20254227039/UIL/Models/huggingface/transformers
export HUGGINGFACE_HUB_CACHE=/public/home/robertchen/tlx20254227039/UIL/Models/huggingface/hub

python scripts/download_models.py
python scripts/download_models_crosslingual.py

unset http_proxy https_proxy HF_HOME TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
```

### 3. 申请 V100 GPU

```bash
srun -N 1 -n 1 -c 6 -p batch \
  --gres=gpu:TeslaV100-SXM2-32GB:1 --pty /bin/bash
```

进入 GPU Shell 后：

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate hmm-uil
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
```

### 4. 跑通 BERT + CLIP

```bash
CONFIG='configs/bert&clip.yaml'
DATASET_ROOT=/public/home/robertchen/tlx20254227039/UIL/Dataset

python scripts/inspect_data.py \
  --config "${CONFIG}" \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir 'outputs/bert&clip/preflight/results'

python scripts/encode_features.py \
  --config "${CONFIG}" \
  --dataset-root "${DATASET_ROOT}" \
  --device cuda

bash scripts/run_hmm.sh \
  "${CONFIG}" "${DATASET_ROOT}" bert_clip_v100
```

### 5. 跑通 XLM-R + M-CLIP

```bash
CONFIG='configs/xlm-r&m-clip.yaml'
DATASET_ROOT=/public/home/robertchen/tlx20254227039/UIL/Dataset

python scripts/inspect_data.py \
  --config "${CONFIG}" \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir 'outputs/xlm-r&m-clip/preflight/results'

python scripts/encode_features.py \
  --config "${CONFIG}" \
  --dataset-root "${DATASET_ROOT}" \
  --device cuda

bash scripts/run_hmm.sh \
  "${CONFIG}" "${DATASET_ROOT}" xlmr_mclip_v100
```

特征缓存完整存在时，可以跳过对应的 `encode_features.py`。训练脚本会完成训练、验证阈值选择和最终测试，结果分别写入：

```text
outputs/bert&clip/<run_id>/
outputs/xlm-r&m-clip/<run_id>/
```
