#!/usr/bin/env python3
"""Evaluate one CAFE checkpoint on multiple FER datasets."""

from __future__ import annotations

import argparse
import csv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

import clip
from generalizable_fer.datasets import build_fer_dataset
from generalizable_fer.model import CafeFER, load_cafe_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Generalizable-FER CAFE on multiple datasets")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--datasets", default="rafdb,ferplus,expw")
    parser.add_argument("--split", default="test")
    parser.add_argument("--clip-model", default="ViT-B/32", help="CLIP model name or local .pt path")
    parser.add_argument("--head", choices=["linear", "channel"], default="linear")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--output-csv", help="Optional path to save the evaluation table")
    return parser.parse_args()


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_eval_transform():
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def evaluate_dataset(model, clip_model, dataset_name: str, split: str, args, device):
    dataset = build_fer_dataset(
        raf_path="data/raf-basic",
        phase=split,
        dataset=dataset_name,
        transform=build_eval_transform(),
        basic_aug=False,
        max_samples=args.max_test_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images, clip_model)
            loss = criterion(logits, labels)
            total_loss += float(loss) * images.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum())
            total_seen += images.size(0)

    return total_correct / total_seen, total_loss / total_seen, total_seen


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    clip_model, _ = clip.load(args.clip_model, device=device)
    clip_model.eval()

    model = CafeFER(head=args.head).to(device)
    load_cafe_checkpoint(model, args.checkpoint, map_location=device, strict=False)
    model.eval()

    rows = []
    print("dataset,split,n,acc,loss")
    for dataset_name in [item.strip() for item in args.datasets.split(",") if item.strip()]:
        acc, loss, n = evaluate_dataset(model, clip_model, dataset_name, args.split, args, device)
        rows.append(
            {
                "dataset": dataset_name,
                "split": args.split,
                "n": n,
                "acc": f"{acc:.6f}",
                "loss": f"{loss:.6f}",
            }
        )
        print(f"{dataset_name},{args.split},{n},{acc:.4f},{loss:.4f}")

    if args.output_csv:
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["dataset", "split", "n", "acc", "loss"])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
