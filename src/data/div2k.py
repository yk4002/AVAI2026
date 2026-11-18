# src/data/div2k.py
#
# DIV2K dataset class for AVAI2026 SR experiments.
# File discovery and HR/LR path pairing are fully implemented.
# The __getitem__ core logic (image loading, cropping, augmentation) is TODO(me).
#
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.image import read_image_bgr, bgr_to_tensor, mod_crop
from src.data.degradation import (
    gen_mixed_kernel,
    add_gaussian_noise,
    make_identity_kernel,
)


# ---------------------------------------------------------------------------
# Expected DIV2K folder layout (see docs/DATA_SETUP.md for download steps):
#
#   data/DIV2K/
#   ├── DIV2K_train_HR/           800 PNG images  (2K resolution)
#   │   ├── 0001.png … 0800.png
#   ├── DIV2K_train_LR_bicubic/
#   │   └── X8/                   800 LR bicubic x8 PNG images
#   │       ├── 0001x8.png … 0800x8.png
#   ├── DIV2K_valid_HR/           100 PNG images
#   │   ├── 0801.png … 0900.png
#   └── DIV2K_valid_LR_bicubic/
#       └── X8/                   100 LR bicubic x8 PNG images
#           ├── 0801x8.png … 0900x8.png
#
# File naming convention (official DIV2K): LR stem = "{hr_stem}x{scale}".
# ---------------------------------------------------------------------------

_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def _collect_image_paths(directory: Path) -> List[Path]:
    """Return sorted list of image paths in *directory*."""
    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}\n"
            f"Have you downloaded DIV2K? See docs/DATA_SETUP.md."
        )
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTS)


def _lr_path_for(hr_path: Path, lr_root: Path, scale: int) -> Path:
    """Return the expected LR path for a given HR image path.

    Convention: data/DIV2K/DIV2K_{split}_LR_bicubic/X{scale}/{stem}x{scale}.png
    """
    return lr_root / f"X{scale}" / f"{hr_path.stem}x{scale}{hr_path.suffix}"


class DIV2KDataset(Dataset):
    """DIV2K dataset for single-image super-resolution.

    Supports two modes (set via config key *lr_generation*):

    ``"preloaded"`` (GAN / Transformer):
        Loads official DIV2K LR bicubic images from disk.
        ``__getitem__`` returns ``(lr_tensor, hr_tensor)``.

    ``"online"`` (Deep Unfolding):
        Generates LR on-the-fly from the HR patch using a random blur kernel,
        stride downsample, and Gaussian noise — matching the USRNet training
        protocol from SISR/data/usrnet_dataset.py.
        ``__getitem__`` returns ``(lr_tensor, hr_tensor, kernel, sigma_tensor)``.

    Args:
        root: Path to the ``data/DIV2K`` directory.
        split: ``"train"`` or ``"valid"``.
        scale: Upscaling factor (8 or 16).
        patch_size: HR patch size for training (ignored for validation).
        patches_per_epoch: Virtual epoch length for training (ignored for validation).
        augment: Whether to apply random flip/rotation during training.
        lr_generation: ``"preloaded"`` or ``"online"``.
        sigma_range: Noise std range on the [0, 1] scale (online mode only).
        iso_sigma_range: Isotropic Gaussian kernel sigma range (online mode).
        aniso_sigma_range: Anisotropic Gaussian kernel sigma range (online mode).
        motion_length_range: Motion blur kernel length range (online mode).
    """

    def __init__(
        self,
        root: "Path | str",
        split: str,
        scale: int,
        patch_size: int = 128,
        patches_per_epoch: int = 4000,
        augment: bool = True,
        lr_generation: str = "preloaded",
        sigma_range: Tuple[float, float] = (0.0, 25.0 / 255.0),
        iso_sigma_range: Tuple[float, float] = (0.7, 2.0),
        aniso_sigma_range: Tuple[float, float] = (0.6, 3.2),
        motion_length_range: Tuple[float, float] = (3.0, 7.0),
    ) -> None:
        assert split in ("train", "valid"), f"split must be 'train' or 'valid', got '{split}'"
        assert lr_generation in ("preloaded", "online"), (
            f"lr_generation must be 'preloaded' or 'online', got '{lr_generation}'"
        )

        self.root = Path(root)
        self.split = split
        self.scale = scale
        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch
        self.augment = augment and split == "train"
        self.lr_generation = lr_generation

        # Degradation parameters (online mode)
        self.sigma_range = sigma_range
        self.iso_sigma_range = iso_sigma_range
        self.aniso_sigma_range = aniso_sigma_range
        self.motion_length_range = motion_length_range

        # Discover HR paths
        hr_subdir = "DIV2K_train_HR" if split == "train" else "DIV2K_valid_HR"
        self.hr_paths: List[Path] = _collect_image_paths(self.root / hr_subdir)

        # Discover LR paths (preloaded mode; also used for validation in online mode)
        lr_root = self.root / (
            "DIV2K_train_LR_bicubic" if split == "train" else "DIV2K_valid_LR_bicubic"
        )
        if lr_generation == "preloaded" or split == "valid":
            self.lr_paths: List[Path] = [
                _lr_path_for(p, lr_root, scale) for p in self.hr_paths
            ]
            # Validate pairing: every expected LR file must exist
            missing = [p for p in self.lr_paths if not p.exists()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} LR image(s) not found.\n"
                    f"First missing: {missing[0]}\n"
                    f"See docs/DATA_SETUP.md for the expected folder layout."
                )
        else:
            self.lr_paths = []  # generated on-the-fly in __getitem__

        print(
            f"DIV2KDataset [{split}] scale=x{scale} lr_generation={lr_generation}: "
            f"{len(self.hr_paths)} HR images loaded."
        )

    # ------------------------------------------------------------------
    # Dataset length
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        # Training: virtual length so each "epoch" samples patches_per_epoch patches
        # Validation: one item per image
        return self.patches_per_epoch if self.split == "train" else len(self.hr_paths)

    # ------------------------------------------------------------------
    # Core __getitem__ — TODO(me)
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int):
        """Load, crop, and return one (lr, hr) pair.

        TRAINING (split="train"):
            1. Pick a random HR image from self.hr_paths.
            2. Load it with read_image_bgr; convert to RGB float32 tensor [3,H,W] in [0,1].
            3. Crop a random patch of size self.patch_size × self.patch_size (HR).
            4. Apply augmentation if self.augment:
               - horizontal flip (p=0.5)
               - vertical flip (p=0.5)
               - random 90° rotation (0 / 90 / 180 / 270°, uniform)
            5a. If lr_generation == "preloaded":
               - Compute the LR patch by bicubic downsampling the HR patch.
                 Use F.interpolate(hr_patch, scale_factor=1/scale, mode='bicubic').
               - Return (lr_patch, hr_patch).
            5b. If lr_generation == "online" (deep unfolding):
               - Generate a random mixed blur kernel via gen_mixed_kernel().
               - Apply it with F.conv2d (groups=3, reflect-pad by kernel_size//2).
               - Downsample by stride: lr_blur[:, ::self.scale, ::self.scale].
               - Sample sigma ~ Uniform(*self.sigma_range); apply add_gaussian_noise().
               - Return (lr_patch, hr_patch, kernel_tensor, sigma_tensor).

        VALIDATION (split="valid"):
            1. Load hr_paths[idx] and lr_paths[idx] from disk.
            2. Apply mod_crop(hr, scale) so H, W are multiples of scale.
               The official DIV2K LR images are already correctly sized.
            3. Convert to tensors.
            4. Return (lr_tensor, hr_tensor).
               (kernel/sigma are NOT returned; validation uses model.infer() which
               provides its own identity kernel for deep unfolding.)

        INPUT / OUTPUT CONTRACT:
            hr_tensor:  float32 [3, H_hr, W_hr]  in [0, 1]   (RGB, C-first)
            lr_tensor:  float32 [3, H_lr, W_lr]  in [0, 1]   where H_lr = H_hr / scale
            kernel:     float32 [1, k, k]         (online mode only)  normalised to sum=1
            sigma:      float32 [1, 1, 1]         (online mode only)  in [0, 1] scale

        REF (SISR):
            Training logic  → SISR/data/usrnet_dataset.py : USRNetTrainDataset.__getitem__
            Validation logic → SISR/data/usrnet_dataset.py : USRNetValidationDataset.__getitem__
            Image loading    → SISR/utils/image.py : read_image_bgr, bgr_to_tensor
            Cropping helpers → SISR/utils/image.py : mod_crop

        WHAT IS DIFFERENT:
            - SISR uses a single dataset per model; here one class handles all three.
            - x8 instead of x4: crop a 128×128 HR patch to get a 16×16 LR patch.
            - For lr_generation="preloaded", SISR does NOT bicubic-downsample the HR
              patch — it loads pre-generated LR images. You should do the same, but
              you need to extract the LR patch that corresponds to the HR patch region.
              Easiest: crop BOTH hr and lr from the same relative top-left corner
              (top_lr = top_hr // scale, left_lr = left_hr // scale).
        """
        # TODO(me): implement __getitem__
        # WHY: without data loading, no training or evaluation is possible.
        # Follow the step-by-step guide in the docstring above.
        # Return types depend on self.lr_generation:
        #   "preloaded"  → (lr_tensor, hr_tensor)
        #   "online"     → (lr_tensor, hr_tensor, kernel, sigma_tensor)
        raise NotImplementedError(
            "TODO(me): implement DIV2KDataset.__getitem__ in src/data/div2k.py"
        )
