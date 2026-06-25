"""Image and webcam inference helpers for the demo scripts."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import clip

from .labels import PROMPT_TEMPLATES, RAFDB_LABELS
from .model import CafeFER, load_cafe_checkpoint


@dataclass
class Prediction:
    label: str
    score: float


@dataclass
class FacePrediction:
    box: tuple[int, int, int, int]
    predictions: List[Prediction]

    @property
    def best(self) -> Prediction:
        return self.predictions[0]


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def find_haar_cascade() -> Optional[str]:
    filename = "haarcascade_frontalface_default.xml"
    candidates = []

    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidates.append(os.path.join(cv2.data.haarcascades, filename))

    cv2_dir = os.path.dirname(getattr(cv2, "__file__", ""))
    candidates.extend(
        [
            os.path.join(cv2_dir, "data", filename),
            os.path.join(sys.prefix, "share", "opencv4", "haarcascades", filename),
            os.path.join(sys.prefix, "share", "OpenCV", "haarcascades", filename),
            os.path.join(sys.prefix, "Library", "etc", "haarcascades", filename),
            os.path.join("/usr/share/opencv4/haarcascades", filename),
            os.path.join("/usr/share/opencv/haarcascades", filename),
        ]
    )

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def detect_faces(image_bgr: np.ndarray, margin: float = 0.18) -> list[tuple[int, int, int, int]]:
    """Detect faces with OpenCV Haar cascade; fall back to the whole image."""

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    faces = []
    cascade_path = find_haar_cascade()
    if cascade_path:
        detector = cv2.CascadeClassifier(cascade_path)
        if not detector.empty():
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    h, w = image_bgr.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    for x, y, bw, bh in faces:
        pad_x = int(bw * margin)
        pad_y = int(bh * margin)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        boxes.append((x1, y1, x2, y2))

    if not boxes:
        boxes.append((0, 0, w, h))
    return boxes


class ExpressionRecognizer:
    """Predict facial expressions with CAFE checkpoint or CLIP zero-shot mode."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        backbone_checkpoint: Optional[str] = None,
        mode: str = "auto",
        head: str = "linear",
        clip_model_name: str = "ViT-B/32",
        device: str = "auto",
        labels: Optional[list[str]] = None,
    ) -> None:
        if mode not in {"auto", "cafe", "zeroshot"}:
            raise ValueError("mode must be one of: auto, cafe, zeroshot")

        self.device = get_device(device)
        self.labels = labels or RAFDB_LABELS
        self.clip_model, self.clip_preprocess = clip.load(clip_model_name, device=self.device)
        self.clip_model.eval()

        self.mode = "cafe" if checkpoint else "zeroshot"
        if mode == "cafe" and not checkpoint:
            raise ValueError("--mode cafe requires --checkpoint")
        if mode == "zeroshot":
            self.mode = "zeroshot"

        self.cafe_model: Optional[CafeFER] = None
        if self.mode == "cafe":
            self.cafe_model = CafeFER(
                num_classes=len(self.labels),
                backbone_checkpoint=backbone_checkpoint,
                imagenet_backbone=False,
                head=head,
            ).to(self.device)
            missing, unexpected = load_cafe_checkpoint(
                self.cafe_model,
                checkpoint,
                map_location=self.device,
                strict=False,
            )
            if missing:
                print(f"Warning: missing checkpoint keys: {list(missing)[:8]}")
            if unexpected:
                print(f"Warning: unexpected checkpoint keys: {list(unexpected)[:8]}")
            self.cafe_model.eval()

            self.cafe_preprocess = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        else:
            self.text_features = self._build_text_features()

    def _build_text_features(self) -> torch.Tensor:
        per_label_features = []
        with torch.no_grad():
            for label in self.labels:
                prompts = [template.format(label) for template in PROMPT_TEMPLATES]
                tokens = clip.tokenize(prompts).to(self.device)
                features = self.clip_model.encode_text(tokens).float()
                features = features / features.norm(dim=-1, keepdim=True)
                averaged = features.mean(dim=0, keepdim=True)
                averaged = averaged / averaged.norm(dim=-1, keepdim=True)
                per_label_features.append(averaged)
        return torch.cat(per_label_features, dim=0)

    def predict_pil(self, image: Image.Image, top_k: int = 3) -> List[Prediction]:
        top_k = max(1, min(top_k, len(self.labels)))
        with torch.no_grad():
            if self.mode == "cafe":
                assert self.cafe_model is not None
                tensor = self.cafe_preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
                logits = self.cafe_model(tensor, self.clip_model)
                probs = F.softmax(logits, dim=-1)[0]
            else:
                tensor = self.clip_preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
                image_features = self.clip_model.encode_image(tensor).float()
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = 100.0 * image_features @ self.text_features.T
                probs = F.softmax(logits, dim=-1)[0]

        values, indices = probs.topk(top_k)
        return [
            Prediction(label=self.labels[int(idx)], score=float(score))
            for score, idx in zip(values.detach().cpu(), indices.detach().cpu())
        ]

    def predict_faces(self, image_bgr: np.ndarray, top_k: int = 3) -> List[FacePrediction]:
        image_pil = bgr_to_pil(image_bgr)
        results = []
        for box in detect_faces(image_bgr):
            crop = image_pil.crop(box)
            results.append(FacePrediction(box=box, predictions=self.predict_pil(crop, top_k=top_k)))
        return results


def draw_predictions(image_bgr: np.ndarray, results: List[FacePrediction]) -> np.ndarray:
    output = image_bgr.copy()
    height, width = output.shape[:2]
    for result in results:
        x1, y1, x2, y2 = result.box
        label = f"{result.best.label} {result.best.score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.58
        thickness = 2
        text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
        text_w, text_h = text_size
        label_w = min(width - x1, text_w + 12)
        label_h = text_h + baseline + 8
        if y1 - label_h >= 0:
            bg_y1 = y1 - label_h
            bg_y2 = y1
            text_y = y1 - baseline - 4
        else:
            bg_y1 = y1
            bg_y2 = min(height, y1 + label_h)
            text_y = min(height - baseline - 2, y1 + text_h + 4)

        cv2.rectangle(output, (x1, y1), (x2, y2), (22, 163, 74), 2)
        cv2.rectangle(output, (x1, bg_y1), (x1 + label_w, bg_y2), (22, 163, 74), -1)
        cv2.putText(
            output,
            label,
            (x1 + 6, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return output
