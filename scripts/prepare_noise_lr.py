#!/usr/bin/env python
# Generate deterministic noisy DIV2K validation LR x8 images (one folder per level).
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import torch
from tqdm import tqdm

from src.data.degradation import add_gaussian_noise
from src.utils.image import bgr_to_tensor, tensor_to_bgr, write_image_bgr


NOISE_LEVELS = (5, 10, 25)


# Write noisy copies of each x8 LR image into one directory per noise level
# (seeded per image so the noise is reproducible across model comparisons).
def _process_images(source_dir: Path, output_dirs: dict[int, Path]) -> None:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"x8 LR image directory not found: {source_dir}")

    image_paths = sorted(source_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in x8 LR directory: {source_dir}")

    for output_dir in output_dirs.values():
        output_dir.mkdir(parents=True, exist_ok=True)

    for image_index, image_path in enumerate(tqdm(image_paths, desc=source_dir.name)):
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        lr = bgr_to_tensor(image_bgr)
        for sigma_255, output_dir in output_dirs.items():
            generator = torch.Generator(device=lr.device)
            generator.manual_seed(42 + image_index)
            noisy_lr = add_gaussian_noise(lr, sigma_255=sigma_255, generator=generator)
            write_image_bgr(tensor_to_bgr(noisy_lr), output_dir / image_path.name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate validation LR x8 images with Gaussian noise."
    )
    parser.add_argument(
        "--data_root",
        default="data",
        help="Directory containing DIV2K_valid_LR_x8/ (default: data)",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = ROOT / data_root

    source_dir = data_root / "DIV2K_valid_LR_x8"
    output_dirs = {
        sigma_255: data_root / f"DIV2K_valid_LR_noise_{sigma_255}"
        for sigma_255 in NOISE_LEVELS
    }
    _process_images(source_dir, output_dirs)

    print("\nGenerated noisy LR x8 images:")
    for sigma_255, output_dir in output_dirs.items():
        print(f"  sigma={sigma_255}/255: {output_dir}")


if __name__ == "__main__":
    main()
