# HMM：Hybrid Multi-modal Model for User Identity Linkage

本项目在豆瓣—IMDb 跨语言演员账户上实现 HMM，并将最终任务保持为账户对二分类。训练使用论文的点积评分与 BPR，验证集负责选择 checkpoint 和点积分数阈值，测试集只应用冻结阈值并输出 Accuracy、Precision、Recall、F1-score。

## 实现边界

严格模式 `configs/hmm_strict.yaml` 包含以下模块，且所有预训练编码器参与微调：

- 文本单模态：`bert-base-uncased`；
- 图片单模态：去分类头的 torchvision ResNet-101 `IMAGENET1K_V2`；
- 视频单模态：`google/vivit-b-16x2-kinetics400`；
- 文本—图片：同一 OpenCLIP `RN101/openai` 的文本塔与图像塔；
- 文本—视频：同一 OpenCLIP `ViT-B-32/openai` 的文本塔与逐帧图像塔；
- 五个独立投影头、余弦相似度门控、Sigmoid 动态模态注意力；
- 平台隔离 Node2Vec、中心语义/结构融合、仅传播结构邻居的局部 GAT；
- 点积评分、source-to-target BPR、Gradient Reversal Layer 域对抗；
- 验证集 F1 模型选择、验证集阈值选择、测试集四项二分类指标。

`bert-base-uncased` 与原始 OpenAI CLIP 并非专门的中英跨语言模型。严格模式不会静默替换它们，因此中文文本表示能力受限，这是原始基线在该数据集上的局限。

`configs/hmm_low_vram.yaml` 不删除任何模态或 HMM 模块，只允许冻结部分视觉编码器、梯度累积、梯度检查点和确定性三元组上限。其结果固定标记为 `HMM-LowVRAM`，不能作为严格 HMM 结果。

## 论文歧义的透明实现

以下细节不是论文明确规定，本工程采用可复现规则：

1. 融合维度 `fusion_dim=256`，可通过 YAML 修改。
2. 相似度标准化在训练时使用当前训练批次全部有效相似度的 z-score，同时累计 running mean/std；验证和测试只使用累计统计量，`eps=1e-6`。
3. 对抗意图通过 GRL 实现：判别器最小化平台交叉熵，用户编码器接收反向梯度。
4. Node2Vec 使用固定种子的二阶随机游走与 Gensim skip-gram；豆瓣和 IMDb 分开训练，严格模式忽略边权。
5. ViViT 与 CLIP 视频分支共享同一组按 `video/clip/frame` 数字顺序均匀采样的原始帧，但分别执行各自预处理。
6. 缺失模态使用显式 mask 和零特征，注意力贡献强制为零；不会复制或借用其他账户数据。
7. 验证阈值按 F1、Accuracy、较大阈值依次打破平局。

## 数据安全

默认只读数据根目录为 `../Dataset`。所有报告、Node2Vec、日志、checkpoint 和预测写入 `HMM/outputs`。配置加载器拒绝把输出写入 `Dataset` 或 HMM 工程外。

真实字段默认映射如下：

- 演员：`actor_id/name/platform/intro/awards/images/videos`；
- 图：`center_id/neighbors/weights`；
- 账户对：`id1/id2/label`。

`attributes` 不进入文本。若其他数据使用不同字段，可修改 YAML 的 `fields` 映射。

## 环境

conda 环境名为 `tlx-bl`，channel 使用 `defaults`，Python 3.10；PyTorch 系列包从官方 CUDA 12.1 index（`https://download.pytorch.org/whl/cu121`）解析，该配置已并入 `requirements.txt` 顶部。原 `environment.yml` 内容为：

```yaml
name: tlx-bl
channels:
  - defaults
dependencies:
  - python=3.10
  - pip
  - pip:
      - --extra-index-url https://download.pytorch.org/whl/cu121
      - -r requirements.txt
```

首次配置（在登录节点完成）：

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
conda create -n tlx-bl -c defaults python=3.10 pip
conda activate tlx-bl
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

模型下载必须在登录/CPU 节点完成，模型清单保存到 `UIL/HMM/hmm`（严格模式）与 `UIL/HMM/hmm_crosslingual`（跨语言模式）。根据 `UIL/Skills/SKILL.md` 在当前命令行临时设置代理与 Hugging Face 缓存后执行：

```bash
python scripts/download_models.py
```

脚本生成 `UIL/HMM/hmm/model_manifest.json`，训练只从该清单的本地路径加载，不在 GPU 作业中联网。

## 数据检查

```bash
python scripts/inspect_data.py \
  --config configs/hmm_strict.yaml \
  --dataset-root ../Dataset \
  --output-dir outputs
```

生成：

- `outputs/data_schema_report.json`
- `outputs/data_integrity_report.json`

发现跨集合无序账户对重复、集合内重复或标签冲突时，脚本以非零状态退出。

## 项目元数据与开发配置

项目元数据、构建与 pytest 配置原位于 `pyproject.toml`，完整内容如下，需要时可据此重建该文件：

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "hmm-uil"
version = "0.1.0"
description = "Hybrid Multi-modal Model for cross-platform user identity linkage"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
addopts = "-ra --basetemp=tests/.pytest_tmp"
```

- 包名 `hmm-uil`，版本 `0.1.0`，Python `>=3.10`；
- setuptools `src` 布局，包位于 `src/`；
- pytest 使用 `pythonpath=["src"]` 支持 src 布局，测试目录为 `tests/`，临时文件写入 `tests/.pytest_tmp`；
- 可编辑安装（`pip install -e .`）需要上述 `pyproject.toml` 存在。

## 单元测试与 synthetic smoke

纯逻辑单元测试（需要 `src` 布局导入支持，见上文 pytest 配置）：

```bash
pytest
```

生成极小 synthetic 数据：

```bash
python scripts/create_synthetic_data.py
```

完整大模型 smoke test 必须在 GPU 分配内运行：

```bash
python scripts/train_hmm.py --config configs/hmm_synthetic_smoke.yaml
```

synthetic 输出只验证端到端程序，不得作为真实实验结果。

## GPU 训练

交互式 GPU 命令必须使用：

```bash
srun -N 1 -n 1 -c 6 -p batch --gres=gpu:1 --pty /bin/bash
```

进入 GPU shell 后：

```bash
cd /public/home/robertchen/tlx20254227039/UIL/HMM
conda activate tlx-bl
nvidia-smi
bash scripts/run_strict.sh configs/hmm_strict.yaml ../Dataset
```

也可提交非交互作业：

```bash
sbatch scripts/submit_hmm.sbatch
```

严格训练默认最多 200 epoch，验证 F1 最优 checkpoint 保存为 `best_checkpoint.pt`。当前 `configs/hmm_strict.yaml` 已采用低峰值显存调度：所有预训练编码器仍参与微调、完整模态和完整三元组保留不变，但训练 `batch_size=1`、`gradient_accumulation_steps=16`，并开启 BERT/ViViT/CLIP 梯度检查点。如果仍发生 OOM，程序会停止并报告位置，不会静默冻结或删除模态。

## 单独评估

训练脚本会在最佳 checkpoint 上完成一次最终测试。若已有只训练未测试的 run，可执行：

```bash
python scripts/evaluate_hmm.py \
  --config outputs/<run_id>/resolved_config.yaml \
  --checkpoint outputs/<run_id>/best_checkpoint.pt
```

若 `test_metrics.json` 已存在，单独评估脚本默认拒绝再次读取测试集。

## 每次正式运行的输出

`outputs/<timestamp>_<experiment_name>/` 包含：

- `resolved_config.yaml`
- `environment.json`
- `data_schema_report.json`
- `data_integrity_report.json`
- `train.log`
- `history.json`
- `best_checkpoint.pt`
- `last_checkpoint.pt`
- `threshold.json`
- `val_predictions.csv`
- `test_predictions.csv`
- `test_metrics.json`

控制台最终输出：

```text
HMM测试集结果：Accuracy为XX.XX%，Precision为XX.XX%，Recall为XX.XX%，F1为XX.XX%。
```

只有真实训练和测试完成后才会产生该行和真实数值。