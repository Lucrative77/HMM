from __future__ import annotations

import datetime
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

try:
    import torch
except ImportError:
    torch = None  # type: ignore


def find_project_root() -> Path:
    """定位当前项目根目录（包含 configs 和 src）。"""
    current = Path(__file__).resolve().parent
    for candidate in (current, current.parent, current.parent.parent):
        if (candidate / "configs").is_dir() and (candidate / "src").is_dir():
            return candidate.resolve()
    return Path(__file__).resolve().parent.parent


def find_uil_root() -> Path:
    """定位 UIL 根目录。"""
    proj = find_project_root()
    curr = proj
    while curr != curr.parent:
        if curr.name == "UIL":
            return curr.resolve()
        curr = curr.parent
    return proj.parent.resolve()


PROJECT_ROOT = find_project_root()
UIL_ROOT = find_uil_root()


def is_within_dir(path: Path | str, parent: Path | str) -> bool:
    """检查真实路径是否位于 parent 目录内。"""
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def ensure_within_uil(path: str | Path, allow_dataset_write: bool = False) -> Path:
    """校验写入路径严格位于 UIL 内部，且不写入只读 Dataset/。"""
    target = Path(path).resolve()
    if not is_within_dir(target, UIL_ROOT):
        raise PermissionError(f"禁止写入 UIL 目录外部: {target} (UIL={UIL_ROOT})")
    dataset_dir = (UIL_ROOT / "Dataset").resolve()
    if not allow_dataset_write and is_within_dir(target, dataset_dir):
        raise PermissionError(f"禁止写入只读 Dataset 目录: {target}")
    return target


def setup_uil_environment(dataset_name: str | None = None, project_root: Path | None = None) -> None:
    """设置缓存、临时目录环境变量至 outputs/<dataset>/ 下（不预先创建 cache/ 或 tmp/）。"""
    proj = (project_root or PROJECT_ROOT).resolve()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True

    base_out = ensure_within_uil(proj / "outputs" / dataset_name if dataset_name else proj / "outputs")

    os.environ["TMPDIR"] = str(base_out)
    os.environ["TEMP"] = str(base_out)
    os.environ["TMP"] = str(base_out)
    tempfile.tempdir = str(base_out)

    cache_dir = base_out / "cache"
    hf_dir = cache_dir / "huggingface"
    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["HF_HUB_CACHE"] = str(hf_dir / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(hf_dir / "transformers")
    os.environ["HF_DATASETS_CACHE"] = str(hf_dir / "datasets")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    torch_dir = cache_dir / "torch"
    os.environ["TORCH_HOME"] = str(torch_dir)
    if torch is not None and hasattr(torch, "hub") and hasattr(torch.hub, "set_dir"):
        try:
            torch.hub.set_dir(str(torch_dir / "hub"))
        except Exception:
            pass

    os.environ["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir / "torchinductor")
    os.environ["TORCH_EXTENSIONS_DIR"] = str(cache_dir / "torch_extensions")
    os.environ["MPLCONFIGDIR"] = str(cache_dir / "matplotlib")
    os.environ["PIP_CACHE_DIR"] = str(cache_dir / "pip")


setup_uil_environment()


def get_beijing_time() -> datetime.datetime:
    return datetime.datetime.now(ZoneInfo("Asia/Shanghai"))


def seed_everything(seed: int) -> None:
    """统一固定 Python、NumPy 与 PyTorch 随机种子。"""
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def capture_environment(device: Any | None = None) -> dict[str, Any]:
    """采集当前 Python / PyTorch / GPU 运行环境信息。"""
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__ if torch is not None else "unavailable",
        "cuda_available": torch.cuda.is_available() if torch is not None else False,
    }
    if torch is not None and torch.cuda.is_available():
        env["cuda_version"] = torch.version.cuda
        env["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if device is not None:
        env["device_used"] = str(device)
    return env


def archive_existing_run(output_root: str | Path) -> dict[Path, Path]:
    """重跑前将旧产物统一重命名为 _before_<YYYYMMDDHH>（冲突时细化到分/秒/序号）。"""
    out_dir = ensure_within_uil(output_root)
    targets = [
        out_dir / "checkpoint" / "best_model.pt",
        out_dir / "logs" / "train.json",
        out_dir / "results" / "result.json",
        out_dir / "results" / "run_metadata.json",
    ]
    meta_path = out_dir / "results" / "run_metadata.json"
    meta_status = None
    if meta_path.is_file():
        try:
            meta_status = json.loads(meta_path.read_text(encoding="utf-8")).get("status")
        except Exception:
            meta_status = "unknown"
    has_prior_train = targets[0].is_file() or targets[2].is_file() or (meta_status not in (None, "validated"))
    existing = [p for p in targets if p.is_file()] if has_prior_train else []
    if not existing:
        return {}

    now = get_beijing_time()
    chosen_tag = next(
        (
            tag
            for fmt in ("%Y%m%d%H", "%Y%m%d%H%M", "%Y%m%d%H%M%S")
            for tag in (f"before_{now.strftime(fmt)}",)
            if not any((p.parent / f"{p.stem}_{tag}{p.suffix}").exists() for p in existing)
        ),
        None,
    )
    if chosen_tag is None:
        idx = 1
        base_tag = f"before_{now.strftime('%Y%m%d%H%M%S')}"
        while any((p.parent / f"{p.stem}_{base_tag}_{idx}{p.suffix}").exists() for p in existing):
            idx += 1
        chosen_tag = f"{base_tag}_{idx}"

    archived: dict[Path, Path] = {}
    for p in existing:
        dest = ensure_within_uil(p.parent / f"{p.stem}_{chosen_tag}{p.suffix}")
        p.rename(dest)
        archived[p] = dest
    return archived


def update_dataset_summary(dataset_name: str) -> Path | None:
    """成组对比实验完成后汇总 outputs/<dataset>/summary.json。"""
    ds_dir = ensure_within_uil(PROJECT_ROOT / "outputs" / dataset_name)
    if not ds_dir.is_dir():
        return None

    experiments: list[dict[str, Any]] = []
    for child in sorted(ds_dir.iterdir()):
        if not child.is_dir() or child.name in ("cache", "tmp", "logs", "checkpoint", "results"):
            continue
        result_file = child / "results" / "result.json"
        if result_file.is_file():
            try:
                metrics = json.loads(result_file.read_text(encoding="utf-8"))
                if isinstance(metrics, dict) and metrics:
                    experiments.append({"experiment_name": child.name, "test_metrics": metrics})
            except Exception:
                pass

    if len(experiments) < 2:
        return None

    summary_file = ensure_within_uil(ds_dir / "summary.json")
    summary_file.write_text(json.dumps({"experiments": experiments}, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_file


class JSONTrainLogger:
    """将结构化运行与逐轮训练日志写入合法 JSON 数组 logs/train.json。"""

    def __init__(self, log_path: str | Path, experiment_name: str | None = None) -> None:
        self.log_path = ensure_within_uil(log_path)
        self.experiment_name = experiment_name
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self._write([])

    def _read(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        try:
            data = json.loads(self.log_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write(self, records: list[dict[str, Any]]) -> None:
        tmp_path = ensure_within_uil(self.log_path.with_suffix(".tmp"))
        tmp_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.log_path)

    def log(self, record: dict[str, Any] | None = None, **kwargs: Any) -> None:
        records = self._read()
        entry: dict[str, Any] = {"timestamp": get_beijing_time().isoformat()}
        if self.experiment_name:
            entry["experiment"] = self.experiment_name
        if isinstance(record, dict):
            entry.update(record)
        entry.update(kwargs)
        records.append(entry)
        self._write(records)

    def log_epoch(
        self,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        learning_rate: float,
        duration_seconds: float,
        validation_metrics: dict[str, Any] | None = None,
        best_updated: bool = False,
    ) -> None:
        prefix = f"[{self.experiment_name}] " if self.experiment_name else ""
        val_acc = f" | val_acc: {validation_metrics['accuracy']:.4f}" if validation_metrics and "accuracy" in validation_metrics else ""
        msg = (
            f"{prefix}Epoch {epoch}/{total_epochs} | train_loss: {train_loss:.4f} | "
            f"lr: {learning_rate:.6f}{val_acc} | time: {duration_seconds:.2f}s | "
            f"best: {'YES' if best_updated else 'NO'}"
        )
        print(msg)
        self.log(
            stage="epoch",
            level="INFO",
            message=msg,
            epoch=epoch,
            total_epochs=total_epochs,
            train_loss=round(float(train_loss), 4),
            learning_rate=learning_rate,
            duration_seconds=round(float(duration_seconds), 2),
            validation_loss=None,
            validation_metrics=validation_metrics,
            best_updated=best_updated,
        )
