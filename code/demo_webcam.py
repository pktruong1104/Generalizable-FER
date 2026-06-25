#!/usr/bin/env python3
"""Run a webcam FER demo. Press q to exit."""

from __future__ import annotations

import argparse

import cv2

from generalizable_fer.inference import ExpressionRecognizer, draw_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generalizable-FER webcam demo")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--checkpoint", help="CAFE checkpoint, e.g. runs/cafe_rafdb/ours_best.pth")
    parser.add_argument("--backbone-checkpoint", help="Optional ResNet-18 face checkpoint")
    parser.add_argument("--mode", choices=["auto", "cafe", "zeroshot"], default="auto")
    parser.add_argument("--head", choices=["linear", "channel"], default="linear")
    parser.add_argument("--clip-model", default="ViT-B/32", help="CLIP model name or local .pt path")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--every-n-frames", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recognizer = ExpressionRecognizer(
        checkpoint=args.checkpoint,
        backbone_checkpoint=args.backbone_checkpoint,
        mode=args.mode,
        head=args.head,
        clip_model_name=args.clip_model,
        device=args.device,
    )
    print(f"Mode: {recognizer.mode}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    frame_idx = 0
    last_results = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % max(1, args.every_n_frames) == 0:
            last_results = recognizer.predict_faces(frame, top_k=args.top_k)
        frame_idx += 1

        annotated = draw_predictions(frame, last_results)
        cv2.imshow("Generalizable-FER webcam", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
