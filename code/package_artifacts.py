#!/usr/bin/env python3
"""Package a Kaggle training run into one downloadable zip file."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


DEFAULT_FILES = [
    "ours_best.pth",
    "ours_final.pth",
    "config.json",
    "metrics.csv",
    "cross_dataset_eval.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package CAFE run artifacts")
    parser.add_argument("--run-dir", default="/kaggle/working/runs/cafe_rafdb")
    parser.add_argument("--output", default="/kaggle/working/cafe_rafdb_artifacts.zip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    files = [run_dir / name for name in DEFAULT_FILES if (run_dir / name).is_file()]
    if not files:
        raise FileNotFoundError(f"No expected artifacts found under {run_dir}")

    with ZipFile(output, "w", compression=ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, arcname=f"{run_dir.name}/{path.name}")

    print(f"created: {output}")
    print("included:")
    for path in files:
        print(f"- {path.name} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
