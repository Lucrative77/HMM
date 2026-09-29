# HMM

## 项目结构

```text
UIL/
├── Dataset/                              # 只读数据集
│   ├── douban-imdb/{douban,imdb,pairs}/
│   └── allocine-kinopoisk/{allocine,kinopoisk,pairs}/
├── Models/                               # 共享预训练模型
└── HMM/
    ├── configs/
    │   ├── douban-imdb/
    │   │   ├── bert&clip.yaml
    │   │   ├── bert-base-multilingual-cased&m-clip.yaml
    │   │   └── xlm-r&m-clip.yaml
    │   └── allocine-kinopoisk/
    │       ├── bert&clip.yaml
    │       ├── bert-base-multilingual-cased&m-clip.yaml
    │       └── xlm-r&m-clip.yaml
    ├── scripts/                           # 数据检查、编码、训练和评估入口
    ├── slurm/                             # 六个实验的 sbatch 作业脚本及日志
    ├── src/                               # HMM 核心代码
    ├── processed/<数据集>/<配置>/         # 特征与 Node2Vec
    └── outputs/<数据集>/<配置>/           # checkpoint、结果和日志
```

## 服务器运行

### 1. 环境与模型

在登录节点执行：

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
bash scripts/setup_env.sh

source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl2
python scripts/download_models.py
python scripts/download_models_crosslingual.py
```

模型已经下载完整时，可以跳过两个下载命令。

### 2. 申请 GPU

```bash
srun -N 1 -n 1 -c 6 -p batch --gres=gpu:1 --pty /bin/bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl2
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
```

### 3. 选择配置

例如运行 AlloCiné–Kinopoisk 的 XLM-R + M-CLIP：

```bash
CONFIG='configs/allocine-kinopoisk/xlm-r&m-clip.yaml'
```

数据集目录可以替换为 `douban-imdb`，配置名可以使用以下任一名称：

```text
bert&clip.yaml
bert-base-multilingual-cased&m-clip.yaml
xlm-r&m-clip.yaml
```

### 4. 检查、编码和训练

```bash
python scripts/inspect_data.py --config "${CONFIG}"
python scripts/encode_features.py --config "${CONFIG}" --device cuda
bash scripts/run_hmm.sh "${CONFIG}"
```

训练、验证或测试文件发生变化后必须重新训练；程序会比较划分指纹并拒绝使用旧 checkpoint。

训练过程使用验证集选择阈值和最佳 checkpoint，随后自动在测试集计算 Accuracy、Precision、Recall 和 F1。结果位于：

```text
outputs/<数据集>/<配置名>/checkpoint/best_model.pt
outputs/<数据集>/<配置名>/results/
outputs/<数据集>/<配置名>/logs/
```

仅在已有 checkpoint 尚未生成测试结果时，可单独评估：

```bash
python scripts/evaluate_hmm.py \
  --config "${CONFIG}" \
  --checkpoint 'outputs/allocine-kinopoisk/xlm-r&m-clip/checkpoint/best_model.pt'
```

### 5. 提交全部六个实验

```bash
sbatch slurm/douban_imdb_bert_clip.sbatch
sbatch slurm/douban_imdb_mbert_mclip.sbatch
sbatch slurm/douban_imdb_xlmr_mclip.sbatch
sbatch slurm/allocine_kinopoisk_bert_clip.sbatch
sbatch slurm/allocine_kinopoisk_mbert_mclip.sbatch
sbatch slurm/allocine_kinopoisk_xlmr_mclip.sbatch
```
