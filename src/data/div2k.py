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


# Return a sorted list of PNG/JPEG image paths in *directory* (raises if absent).
def _collect_images(directory: Path) -> List[Path]:
    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}\n"
            f"Download DIV2K from https://data.vision.ee.ethz.ch/cvl/DIV2K/"
        )
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTS)


# Derive the expected LR path lr_root/{stem}x{scale}{ext} from an HR path and scale.
def _lr_path(hr_path: Path, lr_root: Path, scale: int) -> Path:
    return lr_root / f"{hr_path.stem}x{scale}{hr_path.suffix}"


# Deterministically pick which train images are held out for validation. Depends
# only on (n_images, val_count, val_seed), so "train"/"val" always agree on the
# partition and it is reproducible across runs/machines. Returns the val indices
# into the sorted train image list.
def val_indices(n_images: int, val_count: int, val_seed: int) -> set:
    rng = np.random.RandomState(val_seed)
    chosen = rng.choice(n_images, size=min(val_count, n_images), replace=False)
    return set(int(i) for i in chosen)


# DIV2K dataset — returns (lr, hr) float32 RGB tensors in [0, 1].
# DIV2K ships HR ground truth for train + valid only (its test set has no public
# GT), so the DIV2K *valid* images serve as our held-out test set. Three-way split:
#   "train": DIV2K train images minus a fixed held-out validation subset.
#   "val":   that fixed subset (carved from train) — checkpoint selection only, never reported.
#   "test":  all DIV2K valid images — final reported metrics, never tuned on.
class DIV2KDataset(Dataset):

    # patch_size/patches_per_epoch/augment apply to training only; val_count and
    # val_seed fix the held-out val subset; lr_directory overrides the LR folder name.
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

        # Train and validation use DIV2K train images; test uses valid images.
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

    # Virtual epoch length: patches_per_epoch for training (random sampling),
    # else the actual image count (25 val / 100 test by default).
    def __len__(self) -> int:
        return self.patches_per_epoch if self.is_train else len(self.hr_paths)

    # Return one (lr, hr) pair, both float32 RGB [3, H, W] in [0, 1].
    # Train: random image + a random LR crop whose HR crop is derived as top_lr*scale
    # for exact alignment, then shared random flip/rotate augmentation.
    # Val/test: full image, HR mod_crop'd to a multiple of scale.
    def __getitem__(self, idx: int):
        if self.is_train:
            img_idx = torch.randint(len(self.hr_paths), (1,)).item()
            hr_bgr = read_image_bgr(self.hr_paths[img_idx])
            lr_bgr = read_image_bgr(self.lr_paths[img_idx])

            h_hr, w_hr = hr_bgr.shape[:2]
            h_lr, w_lr = lr_bgr.shape[:2]
            ps = self.patch_size
            lr_ps = ps // self.scale
            # Pick the LR crop position first, then derive the HR position as
            # top_lr * scale so the LR and HR patches correspond exactly. (Picking a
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
