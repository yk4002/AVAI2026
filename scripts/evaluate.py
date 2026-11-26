#!/usr/bin/env python
# scripts/evaluate.py
#
# Evaluation script: given a model checkpoint and a test condition,
# runs inference on the held-out test set (the DIV2K validation images, which
# are never used for model selection) and writes per-image and mean metrics to
# a CSV file, plus saves example SR images.

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.image import tensor_to_bgr, write_image_bgr
from src.data.div2k import DIV2KDataset
from src.data.degradation import add_gaussian_noise
from src.metrics.evaluate import ReferenceMetrics
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def _compute_image_metrics(
    sr: torch.Tensor,
    hr: torch.Tensor,
    metrics: ReferenceMetrics,
    scale: int,
) -> dict:
    """Compute PSNR, SSIM, and LPIPS for one (SR, HR) pair.

    Args:
        sr:      Super-resolved image [1, 3, H_hr, W_hr] float32 in [0, 1].
        hr:      Ground-truth HR image [1, 3, H_hr, W_hr] float32 in [0, 1].
        metrics: ReferenceMetrics instance (use_lpips=True).
        scale:   Upscaling factor used as the border shave (8 or 16).

    Returns:
        dict with keys "psnr" (float), "ssim" (float), "lpips" (float).
    """
    sr_bgr = tensor_to_bgr(sr)
    hr_bgr = tensor_to_bgr(hr)
    return metrics.compute(sr_bgr, hr_bgr, shave=scale)


# ---------------------------------------------------------------------------
# Apply a test condition to an LR batch
# ---------------------------------------------------------------------------

def _apply_condition(
    lr: torch.Tensor,
    condition: str,
    image_index: int,
) -> tuple[torch.Tensor, int]:
    """Apply the test condition to the LR input.

    Returns:
        (lr_modified, actual_scale)  where actual_scale = 16 for x16, else 8.
    """
    if condition == "x8":
        return lr, 8

    if condition.startswith("noise_"):
        sigma_255 = float(condition.split("_")[1])
        # Seed per image for reproducible noise across model comparisons
        g = torch.Generator(device=lr.device).manual_seed(42 + image_index)
        lr = add_gaussian_noise(lr, sigma_255=sigma_255, generator=g)
        return lr, 8

    if condition == "x16":
        return lr, 16

    raise ValueError(
        f"Unknown condition: '{condition}'. "
        f"Use x8, noise_<sigma> (e.g. noise_25), or x16."
    )


# ---------------------------------------------------------------------------
# Strip builder
# ---------------------------------------------------------------------------

def _make_strip(lr_bgr: np.ndarray, sr_bgr: np.ndarray, hr_bgr: np.ndarray) -> np.ndarray:
    """Stack LR | SR | HR side-by-side with labels and a border."""
    panels = [(lr_bgr, "LR"), (sr_bgr, "SR"), (hr_bgr, "HR")]
    h = lr_bgr.shape[0]
    bar_h = max(28, h // 15)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = bar_h / 36.0
    thickness = max(1, bar_h // 18)

    labelled = []
    for img, label in panels:
        bar = np.full((bar_h, img.shape[1], 3), 40, dtype=np.uint8)
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        tx = (img.shape[1] - tw) // 2
        ty = (bar_h + th) // 2
        cv2.putText(bar, label, (tx, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        labelled.append(np.concatenate([bar, img], axis=0))

    strip = np.concatenate(labelled, axis=1)
    b = 4
    return np.pad(strip, ((b, b), (b, b), (0, 0)), constant_values=200)


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate(
    cfg: dict,
    checkpoint_path: "Path | str | None",
    condition: str,
    output_dir: "Path | str",
    device: torch.device,
    split: str = "test",
) -> Path:
    """Evaluate one model under one condition on the chosen split.

    Args:
        cfg:             Config dict (from YAML).
        checkpoint_path: Path to model checkpoint (.pth).
        condition:       Test condition string (see module docstring).
        output_dir:      Directory to save results CSV and SR images.
        device:          Torch device.
        split:           "test" for final reported numbers (the 100 DIV2K valid
                         images), or "val" for tuning / visual QA on the 25
                         held-out train images. Use "val" when choosing
                         hyperparameters so the test set stays untouched.

    Returns:
        Path to the results CSV file.
    """
    output_dir = Path(output_dir)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # --- Load model ---
    model_name = cfg["model"]["name"]
    if "scale" not in cfg["model"]:
        cfg["model"]["scale"] = cfg["dataset"]["scale"]
    model = build_model(model_name, cfg["model"]).to(device)

    if checkpoint_path is not None:
        ckpt = load_checkpoint(checkpoint_path, device)
        if "g_state" in ckpt:
            model.generator.load_state_dict(ckpt["g_state"])
        elif "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        else:
            model.load_state_dict(ckpt)
        print(f"Loaded {model_name} from {checkpoint_path}")
    else:
        print(f"Using {model_name} (no checkpoint needed)")
    model.eval()

    # --- Dataset ---
    dataset_scale = int(cfg["dataset"]["scale"])
    # "test" = the 100 DIV2K valid images (final reported numbers, never tuned on).
    # "val"  = the 25 held-out train images (hyperparameter tuning / visual QA).
    eval_ds = DIV2KDataset(
        root=Path(cfg["dataset"]["root"]),
        split=split,
        scale=dataset_scale,
    )
    valid_loader = DataLoader(eval_ds, batch_size=1, shuffle=False, num_workers=0)

    # --- Metrics ---
    metrics = ReferenceMetrics(device=device, use_lpips=True)

    rows = []
    csv_path = output_dir / "results.csv"

    for i, batch in enumerate(tqdm(valid_loader, desc=f"Eval {model_name}/{condition}")):
        lr = batch[0].to(device)
        hr = batch[1].to(device)

        # Apply condition (add noise / further downscale)
        lr, actual_scale = _apply_condition(lr, condition, image_index=i)

        # Run model inference
        with torch.no_grad():
            sr = model.infer(lr, scale=actual_scale)

        result = _compute_image_metrics(sr, hr, metrics, actual_scale)
        result["image_index"] = i
        result["condition"] = condition
        result["model"] = model_name
        rows.append(result)

        # Save LR | SR | HR strip for every validation image
        hr_bgr = tensor_to_bgr(hr)
        sr_bgr = tensor_to_bgr(sr)
        lr_up = torch.nn.functional.interpolate(
            lr, size=hr.shape[-2:], mode="bicubic", antialias=True
        ).clamp(0.0, 1.0)
        lr_bgr = tensor_to_bgr(lr_up)
        strip = _make_strip(lr_bgr, sr_bgr, hr_bgr)
        write_image_bgr(strip, img_dir / f"{i:04d}_{model_name}_{condition}.png")

    # --- Write CSV ---
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        # Print mean metrics
        for key in ("psnr", "ssim", "lpips"):
            vals = [r[key] for r in rows if key in r]
            if vals:
                print(f"  Mean {key.upper()}: {sum(vals)/len(vals):.4f}")

    print(f"Results saved to {csv_path}")
    return csv_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args():
    """Parse command-line arguments for the evaluation entry point.

    Returns:
        Parsed :class:`argparse.Namespace` with ``config``, ``checkpoint``,
        ``condition``, and ``results_dir`` fields.
    """
    p = argparse.ArgumentParser(description="Evaluate an SR model on DIV2K validation")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", default=None,
                   help="Path to model checkpoint (.pth). Omit for bicubic baseline.")
    p.add_argument("--condition", required=True,
                   help="x8 | noise_10 | noise_25 | noise_50 | x16")
    p.add_argument("--results_dir", default="results",
                   help="Base output directory; outputs go to <results_dir>/<model>/<condition>/ (default: results)")
    p.add_argument("--split", default="test", choices=["test", "val"],
                   help="'test' for final reported numbers (100 DIV2K valid images); "
                        "'val' for tuning / visual QA on the 25 held-out train images "
                        "(keeps the test set untouched). Default: test.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model_name = cfg["model"]["name"]
    # Keep val-split outputs in a separate tree so they never overwrite test results.
    base = ROOT / args.results_dir
    output_dir = (base if args.split == "test" else base / "val") / model_name / args.condition
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        condition=args.condition,
        output_dir=output_dir,
        device=device,
        split=args.split,
    )
