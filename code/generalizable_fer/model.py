"""CAFE-style model used by the paper demo and RAF-DB training script.

The original repository keeps most logic in one training file. This module
keeps the same core idea in importable form:

1. A frozen CLIP image encoder extracts a 512-D generic face feature.
2. A ResNet-18 branch predicts a 512-D sigmoid mask from the same face image.
3. The masked CLIP feature is classified by either the official linear head
   or a paper-style channel-group head.
4. During training, the channel diverse loss encourages class-specific masks.
"""

from __future__ import annotations

import os
import random
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def torch_load_weights(path: str, map_location: str | torch.device = "cpu"):
    """Load tensor-only checkpoints when the PyTorch version supports it."""

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _clean_state_dict(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Normalize common checkpoint wrappers and DataParallel prefixes."""

    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    elif "model_state_dict" in state and isinstance(state["model_state_dict"], dict):
        state = state["model_state_dict"]

    cleaned = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    return cleaned


def load_cafe_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> Tuple[Iterable[str], Iterable[str]]:
    """Load a CAFE checkpoint and return missing/unexpected keys."""

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch_load_weights(checkpoint_path, map_location=map_location)
    state_dict = _clean_state_dict(checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    return missing, unexpected


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(identity)

        out += identity
        return self.relu(out)


class ResNet(nn.Module):
    """Small ResNet implementation matching the names used by the original code."""

    def __init__(
        self,
        block: type[BasicBlock],
        n_blocks: list[int],
        channels: list[int],
        output_dim: int,
    ) -> None:
        super().__init__()
        self.in_channels = channels[0]

        self.conv1 = nn.Conv2d(3, self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, n_blocks[0], channels[0])
        self.layer2 = self._make_layer(block, n_blocks[1], channels[1], stride=2)
        self.layer3 = self._make_layer(block, n_blocks[2], channels[2], stride=2)
        self.layer4 = self._make_layer(block, n_blocks[3], channels[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.in_channels, output_dim)

    def _make_layer(
        self,
        block: type[BasicBlock],
        n_blocks: int,
        channels: int,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = self.in_channels != block.expansion * channels or stride != 1
        layers = [block(self.in_channels, channels, stride, downsample)]
        self.in_channels = block.expansion * channels

        for _ in range(1, n_blocks):
            layers.append(block(self.in_channels, channels))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        pooled = self.avgpool(x)
        features = torch.flatten(pooled, 1)
        return self.fc(features), features


def _load_imagenet_resnet18_weights(resnet: ResNet) -> None:
    from torchvision import models

    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        source = models.resnet18(weights=weights)
    except AttributeError:
        source = models.resnet18(pretrained=True)

    resnet.load_state_dict(source.state_dict(), strict=False)


def build_resnet18(
    checkpoint_path: Optional[str] = None,
    imagenet_pretrained: bool = False,
) -> ResNet:
    """Build the ResNet-18 mask branch and optionally initialize it."""

    resnet = ResNet(
        block=BasicBlock,
        n_blocks=[2, 2, 2, 2],
        channels=[64, 128, 256, 512],
        output_dim=1000,
    )

    if checkpoint_path:
        checkpoint = torch_load_weights(checkpoint_path, map_location="cpu")
        resnet.load_state_dict(_clean_state_dict(checkpoint), strict=False)
    elif imagenet_pretrained:
        _load_imagenet_resnet18_weights(resnet)

    return resnet


def channel_group_logits(features: torch.Tensor, num_classes: int = 7) -> torch.Tensor:
    """Generate logits by max-pooling fixed channel groups.

    This mirrors the channel separation idea in the paper. For a 512-D CLIP
    feature and 7 classes, each class receives 73 consecutive channels and the
    final leftover channel is ignored, matching the official training code.
    """

    if features.ndim != 2:
        raise ValueError(f"Expected a [batch, channels] tensor, got {tuple(features.shape)}")
    channels = features.shape[1]
    group_size = channels // num_classes
    usable = group_size * num_classes
    if group_size == 0:
        raise ValueError("The feature dimension must be at least the number of classes")

    grouped = features[:, :usable].unsqueeze(1)
    return F.max_pool1d(grouped, kernel_size=group_size, stride=group_size).squeeze(1)


def channel_dropout_mask(
    batch_size: int,
    channels: int,
    num_classes: int,
    drop_per_class: int,
    device: torch.device,
) -> torch.Tensor:
    """Create the class-wise random channel mask used by the auxiliary loss."""

    group_size = channels // num_classes
    mask = torch.ones(batch_size, channels, device=device)
    start = 0

    for class_idx in range(num_classes):
        end = start + group_size
        if class_idx == num_classes - 1:
            end = channels

        length = end - start
        drop = min(drop_per_class, max(length - 1, 0))
        values = torch.ones(length, device=device)
        if drop:
            values[-drop:] = 0
        values = values[torch.randperm(length, device=device)]
        mask[:, start:end] = values
        start = end

    return mask


def channel_diverse_loss(
    masked_features: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 7,
    drop_per_class: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the official auxiliary CE loss and the channel diversity loss."""

    channels = masked_features.shape[1]
    group_size = channels // num_classes

    drop_mask = channel_dropout_mask(
        batch_size=masked_features.shape[0],
        channels=channels,
        num_classes=num_classes,
        drop_per_class=drop_per_class,
        device=masked_features.device,
    )
    dropped_logits = channel_group_logits(masked_features * drop_mask, num_classes)
    drop_ce = F.cross_entropy(dropped_logits, targets)

    pooled = channel_group_logits(masked_features, num_classes)
    diverse = 1.0 - pooled.mean() / float(group_size)
    return drop_ce, diverse


class CafeFER(nn.Module):
    """Generalizable FER model from fixed CLIP features and learned masks."""

    def __init__(
        self,
        num_classes: int = 7,
        backbone_checkpoint: Optional[str] = None,
        imagenet_backbone: bool = False,
        head: str = "linear",
    ) -> None:
        super().__init__()
        if head not in {"linear", "channel"}:
            raise ValueError("head must be either 'linear' or 'channel'")

        resnet18 = build_resnet18(backbone_checkpoint, imagenet_backbone)
        children = list(resnet18.children())
        self.features = nn.Sequential(*children[:-2])
        self.features2 = nn.Sequential(*children[-2:-1])
        self.fc = nn.Linear(512, num_classes)
        self.num_classes = num_classes
        self.head = head

    def forward(
        self,
        images: torch.Tensor,
        clip_model: nn.Module,
        targets: Optional[torch.Tensor] = None,
    ):
        with torch.no_grad():
            clip_features = clip_model.encode_image(images)

        feat_map = self.features(images)
        mask_features = torch.flatten(self.features2(feat_map), 1)
        masked_features = clip_features.float() * torch.sigmoid(mask_features.float())

        if self.head == "channel":
            logits = channel_group_logits(masked_features, self.num_classes)
        else:
            logits = self.fc(masked_features)

        if self.training and targets is not None:
            return logits, channel_diverse_loss(masked_features, targets, self.num_classes)
        return logits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
