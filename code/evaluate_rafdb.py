#!/usr/bin/env python3
"""Evaluate a trained CAFE checkpoint on a FER split."""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

import clip
from generalizable_fer.datasets import build_fer_dataset
from generalizable_fer.model import CafeFER, load_cafe_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Generalizable-FER CAFE")
    parser.add_argument("--dataset", choices=["rafdb", "ferplus", "expw", "custom"], default="rafdb")
    parser.add_argument("--split", default="test", help="Evaluation split: test or validation")
    parser.add_argument("--raf-path", default="data/raf-basic")
    parser.add_argument("--data-format", choices=["auto", "rafdb", "csv_folder", "csv_flat", "image_folder"], default="auto")
    parser.add_argument("--dataset-root", default="data/DATASET")
    parser.add_argument("--image-root", default="data")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--test-csv", default="data/test_labels.csv")
    parser.add_argument("--validation-csv")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--clip-model", default="ViT-B/32", help="CLIP model name or local .pt path")
    parser.add_argument("--label-path", default="list_patition_label.txt")
    parser.add_argument("--head", choices=["linear", "channel"], default="linear")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-test-samples", type=int, help="Debug/demo subset size")
    return parser.parse_args()


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    clip_model, _ = clip.load(args.clip_model, device=device)
    clip_model.eval()

    eval_transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = build_fer_dataset(
        raf_path=args.raf_path,
        phase=args.split,
        label_path=args.label_path,
        transform=eval_transform,
        basic_aug=False,
        dataset=args.dataset,
        data_format=args.data_format,
        dataset_root=args.dataset_root,
        image_root=args.image_root,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        validation_csv=args.validation_csv,
        max_samples=args.max_test_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = CafeFER(head=args.head).to(device)
    load_cafe_checkpoint(model, args.checkpoint, map_location=device, strict=False)
    model.eval()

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

    print(
        f"dataset={args.dataset} split={args.split} n={total_seen} "
        f"acc={total_correct / total_seen:.4f} loss={total_loss / total_seen:.4f}"
    )


if __name__ == "__main__":
    main()
