# src/data/div2k.py
#
# DIV2K dataset for super-resolution experiments.
# Returns (lr, hr) tensor pairs, float32 in [0, 1], RGB, channel-first.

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
        lr_root: LR directory for this scale (e.g. ``DIV2K_train_LR_x8``).
        scale:   Upscaling factor (8 or 16).

    Returns:
        Expected path ``lr_root/{stem}x{scale}{ext}``.
    """
    return lr_root / f"{hr_path.stem}x{scale}{hr_path.suffix}"


def val_indices(n_images: int, val_count: int, val_seed: int) -> set:
    """Deterministically choose which train images are held out for validation.

    The selection depends only on (n_images, val_count, val_seed), so "train"
    and "val" always agree on the partition and it is reproducible across runs
    and machines. Returns the set of indices (into the sorted train image list)
    that belong to the validation subset.
    """
    rng = np.random.RandomState(val_seed)
    chosen = rng.choice(n_images, size=min(val_count, n_images), replace=False)
    return set(int(i) for i in chosen)


class DIV2KDataset(Dataset):
    """DIV2K dataset — returns (lr, hr) float32 RGB tensors in [0, 1].

    Three-way split (DIV2K ships HR ground truth for train + valid only; its
    test set has no public ground truth, so the DIV2K *valid* images are used
    as our held-out test set):

      - "train": DIV2K train images minus a fixed held-out validation subset.
      - "val":   that fixed held-out subset (carved from DIV2K train). Used
                 ONLY for checkpoint selection during training — never reported.
      - "test":  all DIV2K valid images. Final reported metrics; never tuned on.

    Args:
        root:              Path to data/DIV2K.
        split:             "train", "val", or "test".
        scale:             Upscaling factor (8 or 16).
        patch_size:        HR crop size for training (ignored for val/test).
        patches_per_epoch: Virtual epoch length for training.
        augment:           Random flip/rotate (train only).
        val_count:         Number of train images held out for validation.
        val_seed:          Seed fixing which train images form the val subset.
        lr_directory:     Optional LR directory name relative to root.
    """

    def __init__(
        self,
        root: "Path | str",
        split: str,
        scale: int,
        patch_size: int = 128,
        patches_per_epoch: int = 4000,
        augment: bool = True,
        val_count: int = 25,
        val_seed: int = 42,
        lr_directory: str | None = None,
    ) -> None:
        assert split in ("train", "val", "test"), \
            "split must be 'train', 'val', or 'test'"
        self.root = Path(root)
        self.split = split
        self.scale = scale
        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch
        self.is_train = split == "train"
        self.augment = augment and self.is_train

        # train/val come from the DIV2K train folders; test from the valid folders.
        source = "valid" if split == "test" else "train"
        hr_subdir = f"DIV2K_{source}_HR"
        all_hr = _collect_images(self.root / hr_subdir)

        if split in ("train", "val"):
            val_idx = val_indices(len(all_hr), val_count, val_seed)
            if split == "train":
                self.hr_paths = [p for i, p in enumerate(all_hr) if i not in val_idx]
            else:  # "val"
                self.hr_paths = [p for i, p in enumerate(all_hr) if i in val_idx]
        else:  # "test"
            self.hr_paths = all_hr

        lr_subdir = lr_directory or f"DIV2K_{source}_LR_x{scale}"
        lr_root = self.root / lr_subdir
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
        Val/test: the actual number of HR images (25 val, 100 test by default).
        """
        return self.patches_per_epoch if self.is_train else len(self.hr_paths)

    def __getitem__(self, idx: int):
        """
        Returns:
            (lr, hr): both float32 tensors [3, H, W] in [0, 1], RGB.

        TRAINING:
            1. Pick a random HR image (ignore idx).
            2. Load its paired HR and LR images using read_image_bgr().
            3. Pick a random LR crop position, derive the HR position as
               top_lr * scale (so the LR and HR patches correspond EXACTLY),
               and crop both.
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
        if self.is_train:
            img_idx = torch.randint(len(self.hr_paths), (1,)).item()
            hr_bgr = read_image_bgr(self.hr_paths[img_idx])
            lr_bgr = read_image_bgr(self.lr_paths[img_idx])

            h_hr, w_hr = hr_bgr.shape[:2]
            h_lr, w_lr = lr_bgr.shape[:2]
            ps = self.patch_size
            lr_ps = ps // self.scale
            # Pick the LR crop position first, then derive the HR position as
            # top_lr * scale so the LR and HR patches correspond EXACTLY. (Picking a
            # random HR position and using top_hr // scale misaligns the pair by up
            # to scale-1 pixels — inconsistent supervision that degrades training.)
            max_top_lr = min(h_lr - lr_ps, (h_hr - ps) // self.scale)
            max_left_lr = min(w_lr - lr_ps, (w_hr - ps) // self.scale)
            top_lr = torch.randint(0, max_top_lr + 1, (1,)).item()
            left_lr = torch.randint(0, max_left_lr + 1, (1,)).item()
            top_hr = top_lr * self.scale
            left_hr = left_lr * self.scale
            lr_crop = lr_bgr[top_lr : top_lr + lr_ps, left_lr : left_lr + lr_ps]
            hr_crop = hr_bgr[top_hr : top_hr + ps, left_hr : left_hr + ps]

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
