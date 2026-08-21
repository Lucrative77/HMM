from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU synthetic smoke test；结果不得作为正式实验指标")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--run-id")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "create_synthetic_data.py")],
        cwd=PROJECT_ROOT,
        check=True,
    )
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "train_hmm.py"),
        "--config",
        str(PROJECT_ROOT / "configs" / "hmm_synthetic_smoke.yaml"),
        "--dataset-root",
        str(PROJECT_ROOT / "tests" / "synthetic" / "dataset"),
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
    ]
    if args.run_id:
        command.extend(("--run-id", args.run_id))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    print("Synthetic smoke 完成；该输出仅用于验证程序链路，不属于真实实验结果。")


if __name__ == "__main__":
    main()