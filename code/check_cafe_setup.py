#!/usr/bin/env python3
"""Check whether the local workspace is ready to train/demo CAFE."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from generalizable_fer.datasets import build_fer_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Generalizable-FER CAFE setup")
    parser.add_argument("--datasets", default="rafdb,ferplus,expw")
    parser.add_argument("--check-legacy", action="store_true")
    parser.add_argument("--raf-path", default="data/raf-basic")
    parser.add_argument("--dataset-root", default="data/DATASET")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--test-csv", default="data/test_labels.csv")
    parser.add_argument("--backbone-checkpoint", default="checkpoints/resnet18_msceleb.pth")
    parser.add_argument("--cafe-checkpoint", default="runs/cafe_rafdb/ours_best.pth")
    return parser.parse_args()


def status(ok: bool, message: str) -> None:
    prefix = "OK" if ok else "MISSING"
    print(f"[{prefix}] {message}")


def check_rafdb(raf_path: str) -> bool:
    root = Path(raf_path)
    label_file = root / "EmoLabel" / "list_patition_label.txt"
    image_dir = root / "Image" / "aligned"

    ok = True
    status(root.is_dir(), f"RAF-DB root: {root}")
    status(label_file.is_file(), f"RAF-DB labels: {label_file}")
    status(image_dir.is_dir(), f"RAF-DB aligned images: {image_dir}")
    ok = root.is_dir() and label_file.is_file() and image_dir.is_dir()

    if ok:
        df = pd.read_csv(label_file, sep=" ", header=None)
        train_count = int(df[0].str.startswith("train").sum())
        test_count = int(df[0].str.startswith("test").sum())
        print(f"RAF-DB split: train={train_count}, test={test_count}")

        sample_name = str(df.iloc[0, 0]).split(".")[0] + "_aligned.jpg"
        sample_path = image_dir / sample_name
        status(sample_path.is_file(), f"sample aligned image: {sample_path}")
        ok = ok and sample_path.is_file()

    return ok


def check_named_dataset(name: str) -> bool:
    print(f"\nDataset: {name}")
    ok = True
    splits = ["train", "test"]
    if name == "ferplus":
        splits.insert(1, "validation")
    for split in splits:
        try:
            ds = build_fer_dataset(
                raf_path="data/raf-basic",
                phase=split,
                dataset=name,
                basic_aug=False,
            )
            counts = pd.Series(ds.labels).value_counts().sort_index()
            counts_text = ", ".join(f"{idx + 1}:{int(count)}" for idx, count in counts.items())
            extra = ""
            if getattr(ds, "ignored_images", 0):
                extra = f", ignored={ds.ignored_images}"
            status(True, f"{name} {split}: n={len(ds)}, labels=({counts_text}){extra}")
        except Exception as exc:
            ok = False
            status(False, f"{name} {split}: {exc}")
    return ok


def check_csv_folder(dataset_root: str, train_csv: str, test_csv: str) -> bool:
    root = Path(dataset_root)
    train_csv_path = Path(train_csv)
    test_csv_path = Path(test_csv)

    status(root.is_dir(), f"CSV-folder dataset root: {root}")
    status(train_csv_path.is_file(), f"train CSV: {train_csv_path}")
    status(test_csv_path.is_file(), f"test CSV: {test_csv_path}")
    status((root / "train").is_dir(), f"train image dir: {root / 'train'}")
    status((root / "test").is_dir(), f"test image dir: {root / 'test'}")

    ok = (
        root.is_dir()
        and train_csv_path.is_file()
        and test_csv_path.is_file()
        and (root / "train").is_dir()
        and (root / "test").is_dir()
    )

    if ok:
        train_df = pd.read_csv(train_csv_path)
        test_df = pd.read_csv(test_csv_path)
        print(f"CSV-folder split: train={len(train_df)}, test={len(test_df)}")
        sample = train_df.iloc[0]
        sample_path = root / "train" / str(int(sample["label"])) / str(sample["image"])
        status(sample_path.is_file(), f"sample image: {sample_path}")
        ok = ok and sample_path.is_file()

    return ok


def main() -> None:
    args = parse_args()
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}")

    raf_ok = False
    csv_ok = False
    if args.check_legacy:
        raf_ok = check_rafdb(args.raf_path)
        csv_ok = check_csv_folder(args.dataset_root, args.train_csv, args.test_csv)
    named_ok = True
    for name in [item.strip() for item in args.datasets.split(",") if item.strip()]:
        named_ok = check_named_dataset(name) and named_ok
    data_ok = raf_ok or csv_ok or named_ok
    backbone_ok = os.path.isfile(args.backbone_checkpoint)
    cafe_ok = os.path.isfile(args.cafe_checkpoint)
    status(backbone_ok, f"face-pretrained ResNet-18 checkpoint: {args.backbone_checkpoint}")
    status(cafe_ok, f"trained CAFE checkpoint: {args.cafe_checkpoint}")

    print("\nNext commands:")
    if not data_ok:
        print("- Put RAF-DB under data/raf-basic, or use CSV-folder data under data/DATASET.")
    if not backbone_ok:
        print("- Put resnet18_msceleb.pth under checkpoints/, or train with --imagenet-backbone as a weaker fallback.")
    if data_ok:
        print(
            "python code/train_rafdb.py --dataset rafdb "
            "--backbone-checkpoint checkpoints/resnet18_msceleb.pth "
            "--output-dir runs/cafe_rafdb --head linear"
        )
        print(
            "python code/evaluate_multi.py --checkpoint runs/cafe_rafdb/ours_best.pth "
            "--datasets rafdb,ferplus,expw --head linear"
        )
    if cafe_ok:
        print(
            "python code/demo_image.py --image outputs/child.jpg "
            f"--checkpoint {args.cafe_checkpoint} --mode cafe --head linear"
        )


if __name__ == "__main__":
    main()
