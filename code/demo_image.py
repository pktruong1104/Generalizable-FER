#!/usr/bin/env python3
"""Run FER inference on one image and optionally save an annotated result."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2

from generalizable_fer.inference import ExpressionRecognizer, draw_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generalizable-FER image demo")
    parser.add_argument("--image", required=True, help="Path to an input face image")
    parser.add_argument("--checkpoint", help="CAFE checkpoint, e.g. runs/cafe_rafdb/ours_best.pth")
    parser.add_argument("--backbone-checkpoint", help="Optional ResNet-18 face checkpoint")
    parser.add_argument("--mode", choices=["auto", "cafe", "zeroshot"], default="auto")
    parser.add_argument("--head", choices=["linear", "channel"], default="linear")
    parser.add_argument("--clip-model", default="ViT-B/32", help="CLIP model name or local .pt path")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--save-output", help="Where to write the annotated image")
    parser.add_argument("--show", action="store_true", help="Open an OpenCV preview window")
    return parser.parse_args()


def default_output_path(image_path: str) -> str:
    stem = Path(image_path).stem
    return os.path.join("outputs", f"{stem}_fer.jpg")


def main() -> None:
    args = parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    recognizer = ExpressionRecognizer(
        checkpoint=args.checkpoint,
        backbone_checkpoint=args.backbone_checkpoint,
        mode=args.mode,
        head=args.head,
        clip_model_name=args.clip_model,
        device=args.device,
    )
    results = recognizer.predict_faces(image, top_k=args.top_k)

    print(f"Mode: {recognizer.mode}")
    for i, result in enumerate(results, start=1):
        x1, y1, x2, y2 = result.box
        preds = ", ".join(f"{p.label}={p.score:.3f}" for p in result.predictions)
        print(f"face {i}: box=({x1},{y1},{x2},{y2}) {preds}")

    annotated = draw_predictions(image, results)
    output_path = args.save_output or default_output_path(args.image)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, annotated)
    print(f"Annotated result: {output_path}")

    if args.show:
        cv2.imshow("Generalizable-FER", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
