# HMM

## 项目结构

```text
UIL/
├── Dataset/                              # 只读数据集
│   ├── douban-imdb/{douban,imdb,pairs}/
│   └── allocine-kinopoisk/{allocine,kinopoisk,pairs}/
├── Models/                               # 所有预训练模型
└── HMM/
    ├── configs/
    │   ├── douban-imdb/
    │   └── allocine-kinopoisk/
    ├── scripts/                          # 检查、编码、训练和评估入口
    ├── slurm/
    │   ├── douban-imdb/                  # 三个实验的批处理脚本
    │   └── allocine-kinopoisk/            # 三个实验的批处理脚本
    ├── src/                              # 核心代码
    ├── processed/<数据集>/<配置名>/       # 特征和 Node2Vec
    └── outputs/<数据集>/<配置名>/         # checkpoint、结果和全部日志
```

每个数据集包含以下三份配置：

```text
bert&clip.yaml
bert-base-multilingual-cased&m-clip.yaml
xlm-r&m-clip.yaml
```

## 服务器运行

服务器项目目录：

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
```

### 1. 准备 tlx-bl2 环境

在登录节点执行：

```bash
bash scripts/setup_env.sh
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl2
python -m pip check
```

### 2. 下载并检查模型

模型已经完整保存在 `UIL/Models/` 时，只运行最后的检查命令即可。需要下载时，代理变量只能在当前登录节点 Shell 中临时设置：

```bash
export http_proxy=http://127.0.0.1:10808
export https_proxy=http://127.0.0.1:10808
python scripts/download_models.py
python scripts/download_models_crosslingual.py
unset http_proxy
unset https_proxy

python scripts/verify_models.py \
  --config 'configs/douban-imdb/bert&clip.yaml' \
  --output 'outputs/douban-imdb/bert&clip/results/model_inventory.json'
```

### 3. 交互式运行一个实验

环境、依赖和模型准备完成后申请 GPU，不指定显卡型号：

```bash
srun -N 1 -n 1 -c 6 -p batch --gres=gpu:1 --time=3-00:00:00 --pty /bin/bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
source /public/home/robertchen/anaconda3/etc/profile.d/conda.sh
conda activate tlx-bl2
nvidia-smi
```

选择配置并依次执行：

```bash
CONFIG='configs/douban-imdb/bert&clip.yaml'
python scripts/inspect_data.py --config "${CONFIG}"
python scripts/encode_features.py --config "${CONFIG}" --device cuda
bash scripts/run_hmm.sh "${CONFIG}"
```

`encode_features.py` 会复用完整且兼容的已有缓存；新增、缺失或损坏的 actor 只补充编码。脚本不会因 metadata、模型或配置不兼容而自动覆盖已有缓存，而是直接报错；仅在确认确实需要全部重编码时才增加 `--force`。

视频按完整 `video_path` 编码：程序按 `clip_XXX/frame_XXX` 的自然顺序合并该视频的全部帧，再统一采样一次；不会把各个 `clip_XXX` 当作独立视频样本。

已有文本和图片缓存时，可运行 `python scripts/reencode_video.py --config "${CONFIG}" --device cuda`，仅替换 ViViT 与 CLIP 视频特征；中断后重新运行会跳过已完成的 actor。

训练脚本仍使用 BPR 与域对抗损失更新参数，但以验证集 BCE 最低值选择 `best_model.pt`；训练结束后使用最佳模型的验证集概率按 Accuracy、F1、接近 0.5、较小阈值的顺序选择阈值并写回 checkpoint，测试集只读取该阈值。数据划分变化后，旧 checkpoint 会因划分指纹不一致而被拒绝。

### 4. 提交六个 Slurm 实验

每个作业会执行数据检查、特征编码、训练、验证和测试。作业日志保存在对应实验的 `outputs/<数据集>/<配置名>/logs/slurm-<作业ID>.log`。

```bash
sbatch 'slurm/douban-imdb/bert&clip.slurm'
sbatch 'slurm/douban-imdb/bert-base-multilingual-cased&m-clip.slurm'
sbatch 'slurm/douban-imdb/xlm-r&m-clip.slurm'
sbatch 'slurm/allocine-kinopoisk/bert&clip.slurm'
sbatch 'slurm/allocine-kinopoisk/bert-base-multilingual-cased&m-clip.slurm'
sbatch 'slurm/allocine-kinopoisk/xlm-r&m-clip.slurm'
```

查看队列和日志：

```bash
squeue -u "$USER" -o "%.18i %.28j %.2t %.10M %.10l %R"
tail -f 'outputs/douban-imdb/bert&clip/logs/slurm-<作业ID>.log'
```

特征缓存已经准备完成时，可提交只检查环境并直接训练的对应脚本；原脚本仍然保留：

```bash
sbatch 'slurm/douban-imdb/bert&clip-train-only.slurm'
sbatch 'slurm/douban-imdb/bert-base-multilingual-cased&m-clip-train-only.slurm'
sbatch 'slurm/douban-imdb/xlm-r&m-clip-train-only.slurm'
sbatch 'slurm/allocine-kinopoisk/bert&clip-train-only.slurm'
sbatch 'slurm/allocine-kinopoisk/bert-base-multilingual-cased&m-clip-train-only.slurm'
sbatch 'slurm/allocine-kinopoisk/xlm-r&m-clip-train-only.slurm'
```

训练专用作业日志位于对应实验的 `outputs/<数据集>/<配置名>/logs/train-only-slurm-<作业ID>.log`。

### 5. 输出位置

```text
outputs/<数据集>/<配置名>/checkpoint/best_model.pt
outputs/<数据集>/<配置名>/results/test_metrics.json
outputs/<数据集>/<配置名>/results/test_predictions.csv
outputs/<数据集>/<配置名>/logs/train.log
```

如果训练已完成但测试结果尚未生成，可单独执行：

```bash
python scripts/evaluate_hmm.py \
  --config 'configs/douban-imdb/bert&clip.yaml' \
  --checkpoint 'outputs/douban-imdb/bert&clip/checkpoint/best_model.pt'
```
