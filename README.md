# HMM

## 1. 项目结构

```text
HMM/
├── README.md
├── requirements.txt
├── constraints.txt
├── .gitignore
├── configs/
│   ├── eiga-cine21/{no_translate,translate}.yaml
│   ├── douban-imdb/{no_translate,translate}.yaml
│   └── allocine-kinopoisk/{no_translate,translate}.yaml
├── src/
│   ├── download_models.py
│   ├── data.py
│   ├── encode.py
│   ├── model.py
│   ├── losses.py
│   ├── train.py
│   ├── evaluate.py
│   ├── runtime.py
│   ├── config.py
│   └── utils.py
├── slurm/
│   ├── eiga-cine21/{no_translate,translate}.slurm
│   ├── douban-imdb/{no_translate,translate}.slurm
│   └── allocine-kinopoisk/{no_translate,translate}.slurm
├── processed/<数据集名>/
│   ├── common/{image_features.pt, video_features.pt, social_features.pt}
│   ├── no_translate/text_features.pt
│   └── translate/text_features.pt
└── outputs/<数据集名>/
    ├── slurm-<作业号>.out
    ├── slurm-<作业号>.err
    ├── summary.json
    └── <方法名>/{checkpoint/best_model.pt, logs/train.json, results/{result.json, run_metadata.json}}
```

## 2. 环境与依赖

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh

# 若环境不存在则创建，已存在直接 conda activate tlx-bl
conda create -n tlx-bl python=3.10 -y
conda activate tlx-bl

python -m pip install --upgrade pip setuptools wheel
python -m pip install --only-binary=:all: numpy==1.26.4 Pillow==11.0.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --only-binary=:all: torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --dry-run --only-binary=:all: -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --only-binary=:all: -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip check
```

## 3. 模型下载（登录节点执行）

```bash
python src/download_models.py --config configs/eiga-cine21/no_translate.yaml
```

## 4. 支持数据集

| 数据集 | 未翻译配置 | 翻译配置 |
| :--- | :--- | :--- |
| `eiga-cine21` | `configs/eiga-cine21/no_translate.yaml` | `configs/eiga-cine21/translate.yaml` |
| `douban-imdb` | `configs/douban-imdb/no_translate.yaml` | `configs/douban-imdb/translate.yaml` |
| `allocine-kinopoisk` | `configs/allocine-kinopoisk/no_translate.yaml` | `configs/allocine-kinopoisk/translate.yaml` |

## 5. 交互式运行（GPU 节点）

```bash
srun -N 1 -n 1 -c 6 -p batch --gres=gpu:1 --pty /bin/bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
conda activate tlx-bl
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi

# 1. 只读数据检查
python src/encode.py --config configs/eiga-cine21/no_translate.yaml --dataset-root ../Dataset/eiga-cine21 --validate-only --device cuda

# 2. 离线特征编码 (FP16，若缓存完整则自动跳过)
python src/encode.py --config configs/eiga-cine21/no_translate.yaml --dataset-root ../Dataset/eiga-cine21 --output-dir processed/eiga-cine21 --device cuda

# 3. 训练与验证选优
python src/train.py --config configs/eiga-cine21/no_translate.yaml --device cuda

# 4. 测试集评估
python src/evaluate.py --config configs/eiga-cine21/no_translate.yaml --checkpoint outputs/eiga-cine21/no_translate/checkpoint/best_model.pt --device cuda

# 5. 运行翻译实验
python src/train.py --config configs/eiga-cine21/translate.yaml --device cuda
python src/evaluate.py --config configs/eiga-cine21/translate.yaml --checkpoint outputs/eiga-cine21/translate/checkpoint/best_model.pt --device cuda

# 检查产物
find outputs/eiga-cine21/no_translate -maxdepth 3 -type f | sort
```

## 6. Slurm 批处理提交

```bash
mkdir -p outputs/eiga-cine21
sbatch slurm/eiga-cine21/no_translate.slurm
sbatch slurm/eiga-cine21/translate.slurm

mkdir -p outputs/douban-imdb
sbatch slurm/douban-imdb/no_translate.slurm
sbatch slurm/douban-imdb/translate.slurm

mkdir -p outputs/allocine-kinopoisk
sbatch slurm/allocine-kinopoisk/no_translate.slurm
sbatch slurm/allocine-kinopoisk/translate.slurm
```
