#!/usr/bin/env python3
"""Train the CAFE-style model on FER datasets."""

from __future__ import annotations

import argparse
import csv
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

import clip
from generalizable_fer.datasets import build_fer_dataset
from generalizable_fer.model import CafeFER, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Generalizable-FER CAFE")
    parser.add_argument("--dataset", choices=["rafdb", "ferplus", "expw", "custom"], default="rafdb")
    parser.add_argument("--eval-split", default="test", help="Evaluation split: test or validation")
    parser.add_argument("--raf-path", default="data/raf-basic")
    parser.add_argument("--data-format", choices=["auto", "rafdb", "csv_folder", "csv_flat", "image_folder"], default="auto")
    parser.add_argument("--dataset-root", default="data/DATASET")
    parser.add_argument("--image-root", default="data")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--test-csv", default="data/test_labels.csv")
    parser.add_argument("--validation-csv")
    parser.add_argument("--label-path", default="list_patition_label.txt")
    parser.add_argument("--output-dir", default="runs/rafdb_cafe")
    parser.add_argument("--clip-model", default="ViT-B/32", help="CLIP model name or local .pt path")
    parser.add_argument("--backbone-checkpoint", help="Face-pretrained ResNet-18 checkpoint")
    parser.add_argument("--imagenet-backbone", action="store_true", help="Use ImageNet ResNet-18 init")
    parser.add_argument("--head", choices=["linear", "channel"], default="linear")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--drop-loss-weight", type=float, default=1.5)
    parser.add_argument("--diverse-loss-weight", type=float, default=5.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-train-samples", type=int, help="Debug/demo subset size")
    parser.add_argument("--max-test-samples", type=int, help="Debug/demo subset size")
    return parser.parse_args()


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_transforms(train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(scale=(0.02, 0.25)),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def run_epoch(model, clip_model, loader, optimizer, device, args, train: bool):
    criterion = nn.CrossEntropyLoss()
    model.train(train)

    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)

        if train:
            logits, (drop_ce, diverse_loss) = model(images, clip_model, labels)
            loss = (
                criterion(logits, labels)
                + args.drop_loss_weight * drop_ce
                + args.diverse_loss_weight * diverse_loss
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                logits = model(images, clip_model)
                loss = criterion(logits, labels)

        total_loss += float(loss.detach()) * images.size(0)
        total_correct += int((logits.argmax(dim=1) == labels).sum())
        total_seen += images.size(0)

    return total_correct / total_seen, total_loss / total_seen


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = get_device(args.device)
    clip_model, _ = clip.load(args.clip_model, device=device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad_(False)

    train_dataset = build_fer_dataset(
        raf_path=args.raf_path,
        phase="train",
        label_path=args.label_path,
        transform=build_transforms(train=True),
        dataset=args.dataset,
        data_format=args.data_format,
        dataset_root=args.dataset_root,
        image_root=args.image_root,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        validation_csv=args.validation_csv,
        max_samples=args.max_train_samples,
    )
    test_dataset = build_fer_dataset(
        raf_path=args.raf_path,
        phase=args.eval_split,
        label_path=args.label_path,
        transform=build_transforms(train=False),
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
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(
        "setup "
        f"dataset={args.dataset} eval_split={args.eval_split} "
        f"train_n={len(train_dataset)} eval_n={len(test_dataset)} "
        f"head={args.head} device={device} batch_size={args.batch_size}"
    )
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        config = vars(args).copy()
        config.update(
            {
                "train_samples": len(train_dataset),
                "eval_samples": len(test_dataset),
                "device_resolved": str(device),
            }
        )
        json.dump(config, f, indent=2)

    model = CafeFER(
        backbone_checkpoint=args.backbone_checkpoint,
        imagenet_backbone=args.imagenet_backbone,
        head=args.head,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)

    best_acc = -1.0
    best_epoch = 0
    metrics_path = os.path.join(args.output_dir, "metrics.csv")
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_acc",
                "train_loss",
                "eval_acc",
                "eval_loss",
                "best_acc",
                "best_epoch",
                "lr",
            ],
        )
        writer.writeheader()

    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_acc, train_loss = run_epoch(model, clip_model, train_loader, optimizer, device, args, True)
        test_acc, test_loss = run_epoch(model, clip_model, test_loader, optimizer, device, args, False)
        scheduler.step()

        improved = test_acc > best_acc
        if improved:
            best_acc = test_acc
            best_epoch = epoch

        print(
            f"epoch={epoch:03d} "
            f"train_acc={train_acc:.4f} train_loss={train_loss:.4f} "
            f"eval_acc={test_acc:.4f} eval_loss={test_loss:.4f} "
            f"best_acc={best_acc:.4f} best_epoch={best_epoch}"
        )

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "best_acc": best_acc,
            "best_epoch": best_epoch,
            "head": args.head,
            "dataset": args.dataset,
            "eval_split": args.eval_split,
            "num_classes": 7,
        }
        torch.save(state, os.path.join(args.output_dir, "ours_final.pth"))
        if improved:
            torch.save(state, os.path.join(args.output_dir, "ours_best.pth"))

        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "train_acc",
                    "train_loss",
                    "eval_acc",
                    "eval_loss",
                    "best_acc",
                    "best_epoch",
                    "lr",
                ],
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_acc": f"{train_acc:.6f}",
                    "train_loss": f"{train_loss:.6f}",
                    "eval_acc": f"{test_acc:.6f}",
                    "eval_loss": f"{test_loss:.6f}",
                    "best_acc": f"{best_acc:.6f}",
                    "best_epoch": best_epoch,
                    "lr": f"{current_lr:.8f}",
                }
            )


if __name__ == "__main__":
    main()
