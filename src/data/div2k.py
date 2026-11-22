# src/data/div2k.py
#
# DIV2K dataset for super-resolution experiments.
# Returns (lr, hr) tensor pairs, float32 in [0, 1], RGB, channel-first.
#
# Expected folder layout (download from https://data.vision.ee.ethz.ch/cvl/DIV2K/):
#
#   data/DIV2K/
#   ├── DIV2K_train_HR/              800 PNG images
#   ├── DIV2K_train_LR_bicubic/X8/   800 LR bicubic x8 PNGs  (0001x8.png …)
#   ├── DIV2K_valid_HR/              100 PNG images
#   └── DIV2K_valid_LR_bicubic/X8/   100 LR bicubic x8 PNGs  (0801x8.png …)
#
# For x16 (Experiment C), first run:  python scripts/prepare_x16_lr.py
# This creates DIV2K_{train,valid}_LR_bicubic/X16/ from the X8/ images.
#
from __future__ import annotations
from pathlib import Path
from typing import List
import numpy as np
import torch
from torch.utils.data import Dataset
from src.utils.image import read_image_bgr, bgr_to_tensor, mod_crop


_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def _collect_images(directory: Path) -> List[Path]:
    """Return a sorted list of image paths in *directory*.

    Args:
        directory: Directory to scan for PNG/JPEG files.

    Returns:
        Sorted list of Path objects with a recognised image extension.

    Raises:
        FileNotFoundError: If *directory* does not exist.
    """
    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}\n"
            f"Download DIV2K from https://data.vision.ee.ethz.ch/cvl/DIV2K/"
        )
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTS)


def _lr_path(hr_path: Path, lr_root: Path, scale: int) -> Path:
    """Derive the expected LR file path from an HR path and scale factor.

    Args:
        hr_path: Path to the HR image (e.g. ``.../0001.png``).
        lr_root: Root LR directory (e.g. ``DIV2K_train_LR_bicubic``).
        scale:   Upscaling factor (8 or 16).

    Returns:
        Expected path under ``lr_root/X{scale}/{stem}x{scale}{ext}``.
    """
    return lr_root / f"X{scale}" / f"{hr_path.stem}x{scale}{hr_path.suffix}"


class DIV2KDataset(Dataset):
    """DIV2K dataset — returns (lr, hr) float32 RGB tensors in [0, 1].

    Args:
        root:              Path to data/DIV2K.
        split:             "train" or "valid".
        scale:             Upscaling factor (8 or 16).
        patch_size:        HR crop size for training (ignored for validation).
        patches_per_epoch: Virtual epoch length for training.
        augment:           Random flip/rotate during training.
    """

    def __init__(
        self,
        root: "Path | str",
        split: str,
        scale: int,
        patch_size: int = 128,
        patches_per_epoch: int = 4000,
        augment: bool = True,
    ) -> None:
        assert split in ("train", "valid"), f"split must be 'train' or 'valid'"
        self.root = Path(root)
        self.split = split
        self.scale = scale
        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch
        self.augment = augment and split == "train"

        hr_subdir = "DIV2K_train_HR" if split == "train" else "DIV2K_valid_HR"
        self.hr_paths = _collect_images(self.root / hr_subdir)

        lr_root = self.root / (
            "DIV2K_train_LR_bicubic" if split == "train" else "DIV2K_valid_LR_bicubic"
        )
        self.lr_paths = [_lr_path(p, lr_root, scale) for p in self.hr_paths]
        missing = [p for p in self.lr_paths if not p.exists()]
        if missing:
            hint = (
                "\nFor x16, run:  python scripts/prepare_x16_lr.py"
                if scale == 16 else
                "\nDownload DIV2K LR bicubic x8 from the official site."
            )
            raise FileNotFoundError(
                f"{len(missing)} LR file(s) not found. First: {missing[0]}{hint}"
            )

        print(f"DIV2KDataset [{split}] x{scale}: {len(self.hr_paths)} images.")

    def __len__(self) -> int:
        """Return the virtual epoch length.

        Training: ``patches_per_epoch`` (images are sampled randomly, not sequentially).
        Validation: the actual number of HR images (100 for DIV2K valid).
        """
        return self.patches_per_epoch if self.split == "train" else len(self.hr_paths)

    def __getitem__(self, idx: int):
        """
        Returns:
            (lr, hr): both float32 tensors [3, H, W] in [0, 1], RGB.

        TRAINING:
            1. Pick a random HR image (ignore idx).
            2. Load its paired HR and LR images using read_image_bgr().
            3. Crop a random patch of size self.patch_size × self.patch_size from HR.
               Crop the matching region from LR:
                   top_lr  = top_hr  // self.scale
                   left_lr = left_hr // self.scale
                   lr_crop = lr[top_lr : top_lr + patch_size//scale,
                                left_lr : left_lr + patch_size//scale]
            4. If self.augment: apply random h-flip (p=0.5), v-flip (p=0.5),
               and random 90° rotation (k=0,1,2,3 chosen uniformly).
               Apply the SAME transform to both hr and lr.
            5. Convert both to float32 tensors using bgr_to_tensor().

        VALIDATION:
            1. Load hr_paths[idx] and lr_paths[idx].
            2. Apply mod_crop(hr_bgr, self.scale) so H and W are multiples of scale.
               (The official DIV2K LR images are already correctly sized.)
            3. Convert both to tensors using bgr_to_tensor().

        REF: use read_image_bgr(), bgr_to_tensor(), mod_crop() from src/utils/image.py.
        """
        if self.split == "train":
            img_idx = torch.randint(len(self.hr_paths), (1,)).item()
            hr_bgr = read_image_bgr(self.hr_paths[img_idx])
            lr_bgr = read_image_bgr(self.lr_paths[img_idx])

            h_hr, w_hr = hr_bgr.shape[:2]
            ps = self.patch_size
            top_hr = torch.randint(0, h_hr - ps + 1, (1,)).item()
            left_hr = torch.randint(0, w_hr - ps + 1, (1,)).item()
            hr_crop = hr_bgr[top_hr : top_hr + ps, left_hr : left_hr + ps]

            lr_ps = ps // self.scale
            top_lr = top_hr // self.scale
            left_lr = left_hr // self.scale
            lr_crop = lr_bgr[top_lr : top_lr + lr_ps, left_lr : left_lr + lr_ps]

            if self.augment:
                if torch.rand(1).item() > 0.5:
                    hr_crop = hr_crop[:, ::-1].copy()
                    lr_crop = lr_crop[:, ::-1].copy()
                if torch.rand(1).item() > 0.5:
                    hr_crop = hr_crop[::-1].copy()
                    lr_crop = lr_crop[::-1].copy()
                k = torch.randint(0, 4, (1,)).item()
                if k > 0:
                    hr_crop = np.rot90(hr_crop, k).copy()
                    lr_crop = np.rot90(lr_crop, k).copy()

            return bgr_to_tensor(lr_crop), bgr_to_tensor(hr_crop)

        else:
            hr_bgr = read_image_bgr(self.hr_paths[idx])
            lr_bgr = read_image_bgr(self.lr_paths[idx])
            hr_bgr = mod_crop(hr_bgr, self.scale)
            return bgr_to_tensor(lr_bgr), bgr_to_tensor(hr_bgr)
