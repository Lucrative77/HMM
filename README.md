# HMM

## 项目结构

```text
UIL/
├── Dataset/                              # 原始数据集，只读
│   ├── douban/{actors.jsonl,edges.jsonl,images/,video_frames/}
│   ├── imdb/{actors.jsonl,edges.jsonl,images/,video_frames/}
│   └── pairs/{train.jsonl,val.jsonl,test.jsonl,groundtruth.jsonl}
├── Models/                               # 本项目使用的五个主模型
│   ├── bert-base-uncased/                # BERT
│   ├── bert-base-multilingual-cased/     # multilingual BERT
│   ├── openclip-vit-b-32-openai/         # CLIP
│   ├── xlm-roberta-base/                 # XLM-R（本项目中的 xlm-r）
│   └── M-CLIP-XLM-Roberta-Large-Vit-B-32/ # M-CLIP
└── HMM/
    ├── configs/
    │   ├── bert&clip.yaml
    │   ├── bert-base-multilingual-cased&m-clip.yaml
    │   └── xlm-r&m-clip.yaml
    ├── scripts/                           # 环境、编码、训练与评估入口
    ├── src/
    │   ├── data/
    │   ├── evaluation/
    │   ├── features/
    │   ├── losses/
    │   ├── models/
    │   ├── training/
    │   └── utils/
    ├── processed/                         # 生成的特征缓存与 Node2Vec
    └── outputs/                           # checkpoint、结果和日志
```

三份 YAML 直接配置 `Models/` 下的具体路径，不使用额外模型清单。演员文本从 `actors.jsonl` 的 `texts` 数组读取；`videos` 中的路径按 `clip_*/frame_*` 读取。ResNet-101、ViViT 和 XLM-R Large 是现有 HMM 实现的辅助骨干。配置文件名含 `&`，Shell 中必须加引号。

## 服务器运行

服务器项目路径：`/public/home/robertchen/tlx20254227039/UIL/HMM`。

### 1. 创建环境

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
bash scripts/setup_env.sh
mkdir -p processed outputs
```

如果截图中的模型尚未准备完整，在登录节点执行：

```bash
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate hmm-uil
python scripts/download_models.py
python scripts/download_models_crosslingual.py
```

### 2. 申请 GPU 并进入环境

```bash
srun -N 1 -n 1 -c 6 -p batch --gres=gpu:1 --pty /bin/bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate hmm-uil
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
```

### 3. BERT + CLIP

```bash
CONFIG='configs/bert&clip.yaml'
DATASET_ROOT=/public/home/robertchen/tlx20254227039/UIL/Dataset

python scripts/inspect_data.py --config "${CONFIG}" --dataset-root "${DATASET_ROOT}" --output-dir 'outputs/bert&clip/preflight/results'
python scripts/encode_features.py --config "${CONFIG}" --dataset-root "${DATASET_ROOT}" --device cuda
bash scripts/run_hmm.sh "${CONFIG}" "${DATASET_ROOT}"
```

### 4. XLM-R + M-CLIP

```bash
CONFIG='configs/xlm-r&m-clip.yaml'
DATASET_ROOT=/public/home/robertchen/tlx20254227039/UIL/Dataset

python scripts/inspect_data.py --config "${CONFIG}" --dataset-root "${DATASET_ROOT}" --output-dir 'outputs/xlm-r&m-clip/preflight/results'
python scripts/encode_features.py --config "${CONFIG}" --dataset-root "${DATASET_ROOT}" --device cuda
bash scripts/run_hmm.sh "${CONFIG}" "${DATASET_ROOT}"
```

### 5. bert-base-multilingual-cased + M-CLIP

```bash
CONFIG='configs/bert-base-multilingual-cased&m-clip.yaml'
DATASET_ROOT=/public/home/robertchen/tlx20254227039/UIL/Dataset

python scripts/inspect_data.py --config "${CONFIG}" --dataset-root "${DATASET_ROOT}" --output-dir 'outputs/bert-base-multilingual-cased&m-clip/preflight/results'
python scripts/encode_features.py --config "${CONFIG}" --dataset-root "${DATASET_ROOT}" --device cuda
bash scripts/run_hmm.sh "${CONFIG}" "${DATASET_ROOT}"
```
