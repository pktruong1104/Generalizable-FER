#!/usr/bin/env python3
"""Kaggle entrypoint for training CAFE.

Run from a Kaggle notebook after adding this package as an input dataset:

    !python /kaggle/input/<dataset-name>/kaggle_train.py --epochs 5

Outputs are written to `/kaggle/working/runs/cafe_<dataset>` by default.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Generalizable-FER CAFE on Kaggle")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dataset", choices=["rafdb", "ferplus", "expw"], default="rafdb")
    parser.add_argument("--eval-split", default="test", help="Split used during training evaluation")
    parser.add_argument("--eval-datasets", default="", help="Optional comma-separated datasets to evaluate after training")
    parser.add_argument("--post-eval-split", default="test", help="Split used by --eval-datasets")
    parser.add_argument("--head", choices=["linear", "channel"], default="linear")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--output-dir")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    return parser.parse_args()


def require_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def require_dir(path: Path) -> str:
    if not path.is_dir():
        raise FileNotFoundError(path)
    return str(path)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent

    train_script = require_file(root / "code" / "train_rafdb.py")
    eval_script = require_file(root / "code" / "evaluate_multi.py")
    require_dir(root / "data")
    backbone = require_file(root / "checkpoints" / "resnet18_msceleb.pth")
    clip_model = require_file(root / "models" / "ViT-B-32.pt")

    output_dir = args.output_dir or f"/kaggle/working/runs/cafe_{args.dataset}"
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        sys.executable,
        train_script,
        "--dataset",
        args.dataset,
        "--backbone-checkpoint",
        backbone,
        "--clip-model",
        clip_model,
        "--output-dir",
        output_dir,
        "--head",
        args.head,
        "--eval-split",
        args.eval_split,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--workers",
        str(args.workers),
        "--device",
        args.device,
        "--lr",
        str(args.lr),
    ]
    if args.max_train_samples is not None:
        cmd.extend(["--max-train-samples", str(args.max_train_samples)])
    if args.max_test_samples is not None:
        cmd.extend(["--max-test-samples", str(args.max_test_samples)])

    print("Running:", flush=True)
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=root)
    print(f"\nDone. Checkpoints: {output_dir}", flush=True)

    if args.eval_datasets:
        eval_cmd = [
            sys.executable,
            eval_script,
            "--checkpoint",
            str(Path(output_dir) / "ours_best.pth"),
            "--datasets",
            args.eval_datasets,
            "--clip-model",
            clip_model,
            "--head",
            args.head,
            "--split",
            args.post_eval_split,
            "--batch-size",
            str(args.batch_size),
            "--workers",
            str(args.workers),
            "--device",
            args.device,
            "--output-csv",
            str(Path(output_dir) / "cross_dataset_eval.csv"),
        ]
        if args.max_test_samples is not None:
            eval_cmd.extend(["--max-test-samples", str(args.max_test_samples)])
        print("\nEvaluating:", flush=True)
        print(" ".join(eval_cmd), flush=True)
        subprocess.run(eval_cmd, check=True, cwd=root)


if __name__ == "__main__":
    main()
