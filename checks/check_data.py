#!/usr/bin/env python
# checks/check_data.py
#
# Sanity checks for data loading and LR/HR size relationships.
# Run from the AVAI2026 project root:
#   python checks/check_data.py --data_root data/DIV2K
#
# WHAT IS CHECKED:
#   1. DIV2K folder structure exists (HR and LR directories).
#   2. HR and LR path pairing is consistent (same number of images, correct naming).
#   3. After __getitem__ is implemented: LR size = HR size / scale.
#   4. After downscale_x2 is implemented: x16 LR size = x8 LR size / 2.
#
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch


def _run(name: str, fn):
    try:
        status, detail = fn()
        print(f"[{status:<5}] {name}" + (f"  -- {detail}" if detail else ""))
    except NotImplementedError as e:
        print(f"[TODO]  {name}  -- {e}")
    except FileNotFoundError as e:
        print(f"[SKIP]  {name}  -- data not found: {e}")
    except AssertionError as e:
        print(f"[FAIL]  {name}  -- {e}")
    except Exception as e:
        print(f"[FAIL]  {name}  -- {type(e).__name__}: {e}")


def _make_checks(data_root: Path, scale: int = 8):

    def check_hr_dir():
        hr_dir = data_root / "DIV2K_valid_HR"
        if not hr_dir.exists():
            raise FileNotFoundError(hr_dir)
        pngs = list(hr_dir.glob("*.png"))
        assert len(pngs) == 100, f"Expected 100 HR images, found {len(pngs)}"
        return "PASS", f"{len(pngs)} HR images in {hr_dir.name}"

    def check_lr_dir():
        lr_dir = data_root / "DIV2K_valid_LR_bicubic" / f"X{scale}"
        if not lr_dir.exists():
            raise FileNotFoundError(lr_dir)
        pngs = list(lr_dir.glob("*.png"))
        assert len(pngs) == 100, f"Expected 100 LR images, found {len(pngs)}"
        return "PASS", f"{len(pngs)} LR x{scale} images in {lr_dir.name}"

    def check_pairing():
        from src.data.div2k import DIV2KDataset
        ds = DIV2KDataset(root=data_root, split="valid", scale=scale)
        assert len(ds.hr_paths) == len(ds.lr_paths), (
            f"HR count ({len(ds.hr_paths)}) != LR count ({len(ds.lr_paths)})"
        )
        # Spot-check first pair naming
        hr_stem = ds.hr_paths[0].stem
        lr_stem = ds.lr_paths[0].stem
        assert lr_stem == f"{hr_stem}x{scale}", (
            f"Naming mismatch: HR={hr_stem}, LR={lr_stem} (expected {hr_stem}x{scale})"
        )
        return "PASS", f"100 pairs matched ({hr_stem}.png ? {lr_stem}.png)"

    def check_getitem_lr_hr_ratio():
        """LR spatial size should be HR / scale."""
        from src.data.div2k import DIV2KDataset
        ds = DIV2KDataset(root=data_root, split="valid", scale=scale)
        item = ds[0]
        lr, hr = item[0], item[1]
        expected_h = hr.shape[1] // scale
        expected_w = hr.shape[2] // scale
        assert lr.shape[1] == expected_h and lr.shape[2] == expected_w, (
            f"LR size {lr.shape[1:]} != HR size {hr.shape[1:]} / {scale} = "
            f"({expected_h}, {expected_w})"
        )
        assert lr.min() >= 0.0 and lr.max() <= 1.0, "LR tensor out of [0,1]"
        assert hr.min() >= 0.0 and hr.max() <= 1.0, "HR tensor out of [0,1]"
        return "PASS", (
            f"HR {tuple(hr.shape)} / {scale} = LR {tuple(lr.shape)} (ok)  "
            f"values in [0,1] (ok)"
        )

    def check_x16_lr_size():
        """x16 LR = x8 LR downscaled x2."""
        from src.data.div2k import DIV2KDataset
        from src.data.degradation import downscale_x2
        ds = DIV2KDataset(root=data_root, split="valid", scale=scale)
        item = ds[0]
        lr_x8 = item[0].unsqueeze(0)   # [1,3,H_lr,W_lr]
        lr_x16 = downscale_x2(lr_x8)
        expected_h = lr_x8.shape[2] // 2
        expected_w = lr_x8.shape[3] // 2
        assert lr_x16.shape[2] == expected_h and lr_x16.shape[3] == expected_w, (
            f"x16 LR size {lr_x16.shape[2:]} != x8 LR size {lr_x8.shape[2:]} / 2"
        )
        return "PASS", (
            f"x8 LR {tuple(lr_x8.shape[2:])} -> x16 LR {tuple(lr_x16.shape[2:])} (ok)"
        )

    return [
        ("DIV2K valid HR directory (100 images)", check_hr_dir),
        (f"DIV2K valid LR x{scale} directory (100 images)", check_lr_dir),
        ("HR/LR pairing and filename convention", check_pairing),
        (f"__getitem__: LR size = HR / {scale}", check_getitem_lr_hr_ratio),
        ("downscale_x2: x16 LR = x8 LR / 2", check_x16_lr_size),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Check DIV2K data loading")
    p.add_argument("--data_root", default="data/DIV2K",
                   help="Path to data/DIV2K directory")
    p.add_argument("--scale", type=int, default=8)
    args = p.parse_args()

    data_root = ROOT / args.data_root

    print("=" * 60)
    print(f"Data checks  (data_root={data_root}, scale=x{args.scale})")
    print("=" * 60)
    for name, fn in _make_checks(data_root, args.scale):
        _run(name, fn)
    print("=" * 60)
    print("SKIP = data directory not found (download DIV2K first; see docs/DATA_SETUP.md)")
    print("TODO = function raises NotImplementedError (implement __getitem__ or downscale_x2)")
