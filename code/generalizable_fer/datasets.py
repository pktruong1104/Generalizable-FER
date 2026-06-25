"""Dataset utilities for FER experiments."""

from __future__ import annotations

import os
import random
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


DATASET_SPECS = {
    "rafdb": {
        "data_format": "csv_folder",
        "dataset_root": "data/RAF-DB/DATASET",
        "train_csv": "data/RAF-DB/train_labels.csv",
        "test_csv": "data/RAF-DB/test_labels.csv",
    },
    "expw": {
        "data_format": "csv_flat",
        "image_root": "data/Expw",
        "train_csv": "data/Expw/train_labels.csv",
        "test_csv": "data/Expw/test_labels.csv",
    },
    "ferplus": {
        "data_format": "image_folder",
        "dataset_root": "data/FERPlus",
    },
}

FERPLUS_CLASS_TO_LABEL = {
    "suprise": 1,
    "surprise": 1,
    "fear": 2,
    "disgust": 3,
    "happy": 4,
    "happiness": 4,
    "sad": 5,
    "sadness": 5,
    "angry": 6,
    "anger": 6,
    "neutral": 7,
    # CAFE/RAF-DB uses seven classes. FERPlus contempt is ignored by default.
    "contempt": None,
}


def split_csv_path(phase: str, train_csv: str, test_csv: str, validation_csv: Optional[str]) -> str:
    if phase == "train":
        return train_csv
    if phase in {"val", "valid", "validation"} and validation_csv:
        return validation_csv
    return test_csv


def add_gaussian_noise(image: np.ndarray, mean: float = 0.0, var: float = 30.0) -> np.ndarray:
    std = var ** 0.5
    noisy = image + np.random.normal(mean, std, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


class RafDbDataset(Dataset):
    """RAF-DB loader matching the official folder layout.

    Expected layout:
        data/raf-basic/
            EmoLabel/list_patition_label.txt
            Image/aligned/train_00001_aligned.jpg
            Image/aligned/test_0001_aligned.jpg
    """

    def __init__(
        self,
        raf_path: str,
        phase: str,
        label_path: str = "list_patition_label.txt",
        transform: Optional[object] = None,
        basic_aug: bool = True,
    ) -> None:
        if phase not in {"train", "test"}:
            raise ValueError("phase must be 'train' or 'test'")

        self.raf_path = raf_path
        self.phase = phase
        self.transform = transform
        self.basic_aug = basic_aug

        label_file = os.path.join(raf_path, "EmoLabel", label_path)
        if phase == "test":
            label_file = os.path.join(raf_path, "EmoLabel", "list_patition_label.txt")
        if not os.path.isfile(label_file):
            raise FileNotFoundError(f"RAF-DB label file not found: {label_file}")

        df = pd.read_csv(label_file, sep=" ", header=None)
        split_prefix = "train" if phase == "train" else "test"
        dataset = df[df[0].str.startswith(split_prefix)]

        self.labels = dataset.iloc[:, 1].values.astype(np.int64) - 1
        self.file_paths = []
        for name in dataset.iloc[:, 0].values:
            stem = str(name).split(".")[0]
            self.file_paths.append(os.path.join(raf_path, "Image", "aligned", f"{stem}_aligned.jpg"))

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        path = self.file_paths[idx]
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.phase == "train" and self.basic_aug and random.random() > 0.5:
            image = add_gaussian_noise(image)

        if self.transform is not None:
            image = self.transform(image)

        label = int(self.labels[idx])
        return image, torch.tensor(label, dtype=torch.long), idx


class CsvFolderFerDataset(Dataset):
    """FER loader for CSV labels plus split/class folders.

    Expected layout:
        data/train_labels.csv
        data/test_labels.csv
        data/DATASET/train/1/train_00001_aligned.jpg
        data/DATASET/test/1/test_0002_aligned.jpg

    Labels are 1-based and match the RAF-DB basic-expression order.
    """

    def __init__(
        self,
        dataset_root: str,
        csv_path: str,
        phase: str,
        transform: Optional[object] = None,
        basic_aug: bool = True,
        max_samples: Optional[int] = None,
    ) -> None:
        if phase not in {"train", "test"}:
            raise ValueError("phase must be 'train' or 'test'")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV label file not found: {csv_path}")

        self.dataset_root = dataset_root
        self.phase = phase
        self.transform = transform
        self.basic_aug = basic_aug

        df = pd.read_csv(csv_path)
        if not {"image", "label"}.issubset(df.columns):
            raise ValueError(f"{csv_path} must contain 'image' and 'label' columns")
        if max_samples is not None:
            df = df.head(max_samples)

        self.labels = df["label"].values.astype(np.int64) - 1
        self.file_paths = []
        for image_name, label in zip(df["image"].values, df["label"].values):
            self.file_paths.append(
                os.path.join(dataset_root, phase, str(int(label)), str(image_name))
            )

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        path = self.file_paths[idx]
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.phase == "train" and self.basic_aug and random.random() > 0.5:
            image = add_gaussian_noise(image)

        if self.transform is not None:
            image = self.transform(image)

        label = int(self.labels[idx])
        return image, torch.tensor(label, dtype=torch.long), idx


class CsvFlatFerDataset(Dataset):
    """FER loader for CSV labels with images stored directly under one folder."""

    def __init__(
        self,
        image_root: str,
        csv_path: str,
        phase: str,
        transform: Optional[object] = None,
        basic_aug: bool = True,
        max_samples: Optional[int] = None,
    ) -> None:
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV label file not found: {csv_path}")

        self.image_root = image_root
        self.phase = phase
        self.transform = transform
        self.basic_aug = basic_aug

        df = pd.read_csv(csv_path)
        if not {"image", "label"}.issubset(df.columns):
            raise ValueError(f"{csv_path} must contain 'image' and 'label' columns")
        if max_samples is not None:
            df = df.head(max_samples)

        self.labels = df["label"].values.astype(np.int64) - 1
        self.file_paths = [os.path.join(image_root, str(name)) for name in df["image"].values]

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        path = self.file_paths[idx]
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.phase == "train" and self.basic_aug and random.random() > 0.5:
            image = add_gaussian_noise(image)

        if self.transform is not None:
            image = self.transform(image)

        label = int(self.labels[idx])
        return image, torch.tensor(label, dtype=torch.long), idx


class ImageFolderFerDataset(Dataset):
    """FER loader for split/class-folder datasets such as FERPlus."""

    def __init__(
        self,
        dataset_root: str,
        phase: str,
        transform: Optional[object] = None,
        basic_aug: bool = True,
        class_to_label: Optional[dict[str, Optional[int]]] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        class_to_label = class_to_label or FERPLUS_CLASS_TO_LABEL
        split_dir = os.path.join(dataset_root, phase)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        self.dataset_root = dataset_root
        self.phase = phase
        self.transform = transform
        self.basic_aug = basic_aug
        self.file_paths = []
        labels = []
        ignored = 0

        for class_name in sorted(os.listdir(split_dir)):
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            label = class_to_label.get(class_name.lower())
            if label is None:
                ignored += len(
                    [
                        name
                        for name in os.listdir(class_dir)
                        if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
                    ]
                )
                continue
            for name in sorted(os.listdir(class_dir)):
                if not name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                self.file_paths.append(os.path.join(class_dir, name))
                labels.append(label - 1)
                if max_samples is not None and len(self.file_paths) >= max_samples:
                    break
            if max_samples is not None and len(self.file_paths) >= max_samples:
                break

        if not self.file_paths:
            raise FileNotFoundError(f"No supported images found under {split_dir}")
        self.labels = np.array(labels, dtype=np.int64)
        self.ignored_images = ignored

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        path = self.file_paths[idx]
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.phase == "train" and self.basic_aug and random.random() > 0.5:
            image = add_gaussian_noise(image)

        if self.transform is not None:
            image = self.transform(image)

        label = int(self.labels[idx])
        return image, torch.tensor(label, dtype=torch.long), idx


def build_fer_dataset(
    raf_path: str,
    phase: str,
    label_path: str = "list_patition_label.txt",
    transform: Optional[object] = None,
    basic_aug: bool = True,
    dataset: str = "custom",
    data_format: str = "auto",
    dataset_root: str = "data/DATASET",
    image_root: str = "data",
    train_csv: str = "data/train_labels.csv",
    test_csv: str = "data/test_labels.csv",
    validation_csv: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Dataset:
    """Build a FER dataset from a named spec or custom paths."""

    if dataset not in {"custom", "auto", *DATASET_SPECS.keys()}:
        raise ValueError(f"Unknown dataset: {dataset}")
    if dataset in DATASET_SPECS:
        spec = DATASET_SPECS[dataset]
        data_format = spec["data_format"]
        dataset_root = spec.get("dataset_root", dataset_root)
        image_root = spec.get("image_root", image_root)
        train_csv = spec.get("train_csv", train_csv)
        test_csv = spec.get("test_csv", test_csv)
        validation_csv = spec.get("validation_csv", validation_csv)

    if data_format not in {"auto", "rafdb", "csv_folder", "csv_flat", "image_folder"}:
        raise ValueError("data_format must be one of: auto, rafdb, csv_folder, csv_flat, image_folder")

    csv_path = split_csv_path(phase, train_csv, test_csv, validation_csv)
    csv_ready = os.path.isfile(csv_path) and os.path.isdir(os.path.join(dataset_root, phase))
    csv_flat_ready = os.path.isfile(csv_path) and os.path.isdir(image_root)
    image_folder_ready = os.path.isdir(os.path.join(dataset_root, phase))
    raf_ready = os.path.isfile(os.path.join(raf_path, "EmoLabel", label_path))

    if data_format == "csv_folder" or (data_format == "auto" and csv_ready):
        return CsvFolderFerDataset(
            dataset_root=dataset_root,
            csv_path=csv_path,
            phase=phase,
            transform=transform,
            basic_aug=basic_aug,
            max_samples=max_samples,
        )

    if data_format == "csv_flat" or (data_format == "auto" and csv_flat_ready):
        return CsvFlatFerDataset(
            image_root=image_root,
            csv_path=csv_path,
            phase=phase,
            transform=transform,
            basic_aug=basic_aug,
            max_samples=max_samples,
        )

    if data_format == "image_folder" or (data_format == "auto" and image_folder_ready):
        return ImageFolderFerDataset(
            dataset_root=dataset_root,
            phase=phase,
            transform=transform,
            basic_aug=basic_aug,
            max_samples=max_samples,
        )

    if data_format == "rafdb" or (data_format == "auto" and raf_ready):
        dataset = RafDbDataset(
            raf_path=raf_path,
            phase=phase,
            label_path=label_path,
            transform=transform,
            basic_aug=basic_aug,
        )
        if max_samples is not None:
            dataset.file_paths = dataset.file_paths[:max_samples]
            dataset.labels = dataset.labels[:max_samples]
        return dataset

    raise FileNotFoundError(
        "No supported FER dataset layout found. Checked RAF-DB under "
        f"{raf_path}, CSV-folder under {dataset_root}, CSV-flat under {image_root}, "
        f"and image-folder under {dataset_root}."
    )
