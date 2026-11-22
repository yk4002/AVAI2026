#!/usr/bin/env python
# scripts/prepare_x16_lr.py
#
# Pre-generate x16 LR images from the official DIV2K x8 LR bicubic images.
# Run this ONCE before training at x16
#
# Usage (from project root):
#   python scripts/prepare_x16_lr.py --data_root data/DIV2K
#
# Output:
#   data/DIV2K/DIV2K_train_LR_bicubic/X16/   (800 images, {stem}x16.png)
#   data/DIV2K/DIV2K_valid_LR_bicubic/X16/   (100 images, {stem}x16.png)
#
# Convention: bicubic downscale ×0.5 with antialias=True.
# This matches the src/data/degradation.py:downscale_x2 convention.
#
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def _bicubic_half(img_bgr: np.ndarray) -> np.ndarray:
    """Bicubic 0.5× downscale of a BGR uint8 image, returned as BGR uint8."""
    t = torch.from_numpy(img_bgr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, scale_factor=0.5, mode="bicubic", antialias=True)
    t = t.clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).numpy()
    return (t * 255.0 + 0.5).astype(np.uint8)


def _process_split(x8_dir: Path, x16_dir: Path) -> None:
    """Downscale all x8 PNGs in *x8_dir* by ×0.5 and write to *x16_dir*.

    Args:
        x8_dir:  Directory containing x8 LR PNG images.
        x16_dir: Destination directory for the generated x16 images.
                 Created if it does not exist.
    """
    x16_dir.mkdir(parents=True, exist_ok=True)
    x8_paths = sorted(x8_dir.glob("*.png"))
    if not x8_paths:
        print(f"  [SKIP] No PNG images found in {x8_dir}")
        return
    print(f"  {len(x8_paths)} images: {x8_dir.name} → {x16_dir.name}")
    for p in tqdm(x8_paths, desc=x8_dir.name):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  [WARN] Could not read: {p}")
            continue
        img_half = _bicubic_half(img)
        new_name = p.stem.replace("x8", "x16") + ".png"
        cv2.imwrite(str(x16_dir / new_name), img_half)


def main():
    """Entry point: parse args, then generate x16 LR images for both splits."""
    p = argparse.ArgumentParser(
        description="Prepare DIV2K x16 LR images for Experiment C (GAN / Transformer)"
    )
    p.add_argument("--data_root", default="data/DIV2K",
                   help="Path to data/DIV2K directory (default: data/DIV2K)")
    args = p.parse_args()

    root = Path(args.data_root)
    if not root.is_absolute():
        root = ROOT / root

    if not root.exists():
        print(f"[ERROR] data_root not found: {root}")
        sys.exit(1)

    for split in ("train", "valid"):
        x8_dir = root / f"DIV2K_{split}_LR_bicubic" / "X8"
        x16_dir = root / f"DIV2K_{split}_LR_bicubic" / "X16"
        if not x8_dir.exists():
            print(f"[SKIP] {split}: x8 directory not found: {x8_dir}")
            continue
        _process_split(x8_dir, x16_dir)

    print("\nDone.")
    print("Next steps:")
    print("  python scripts/train.py --config configs/gan_x16.yaml")
    print("  python scripts/train.py --config configs/transformer_x16.yaml")


if __name__ == "__main__":
    main()
