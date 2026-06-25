#!/usr/bin/env python3
"""Download the MS-Celeb-1M pretrained ResNet-18 backbone used by FER models."""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request

from tqdm import tqdm


URL = "https://huggingface.co/PatrickStarL/SIT-FER/resolve/main/resnet18_msceleb.pth?download=true"
SHA256 = "734341508e3ddbcd181e40da0173cf2c77cd0de3bc2455715cc1b7f42a63a6f6"


class DownloadProgress:
    def __init__(self) -> None:
        self.bar = None

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        if self.bar is None:
            self.bar = tqdm(total=total_size, unit="B", unit_scale=True, ncols=80)
        downloaded = block_num * block_size
        self.bar.update(downloaded - self.bar.n)
        if downloaded >= total_size:
            self.bar.close()


def sha256sum(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download resnet18_msceleb.pth")
    parser.add_argument("--output", default="checkpoints/resnet18_msceleb.pth")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if os.path.isfile(args.output) and not args.force:
        current = sha256sum(args.output)
        if current == SHA256:
            print(f"Already exists and checksum is valid: {args.output}")
            return
        raise RuntimeError(
            f"Existing file has wrong SHA256: {args.output}\n"
            f"expected={SHA256}\nactual={current}\n"
            "Run with --force to replace it."
        )

    print(f"Downloading backbone to {args.output}")
    urllib.request.urlretrieve(URL, args.output, DownloadProgress())
    current = sha256sum(args.output)
    if current != SHA256:
        raise RuntimeError(f"SHA256 mismatch: expected={SHA256}, actual={current}")
    print(f"Downloaded and verified: {args.output}")


if __name__ == "__main__":
    main()
