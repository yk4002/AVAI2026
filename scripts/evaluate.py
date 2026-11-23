#!/usr/bin/env python
# scripts/evaluate.py
#
# Evaluation script: given a model checkpoint and a test condition,
# runs inference on the DIV2K validation set and writes per-image and
# mean metrics to a CSV file, plus saves example SR images.

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.image import tensor_to_bgr, write_image_bgr
from src.data.div2k import DIV2KDataset
from src.data.degradation import add_gaussian_noise, downscale_x2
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
    if condition == "baseline_x8":
        return lr, 8

    if condition.startswith("noise_"):
        sigma_255 = float(condition.split("_")[1])
        # Seed per image for reproducible noise across model comparisons
        g = torch.Generator(device=lr.device).manual_seed(42 + image_index)
        lr = add_gaussian_noise(lr, sigma_255=sigma_255, generator=g)
        return lr, 8

    if condition == "x16":
        lr = downscale_x2(lr)
        return lr, 16

    raise ValueError(
        f"Unknown condition: '{condition}'. "
        f"Use baseline_x8, noise_<sigma> (e.g. noise_25), or x16."
    )


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate(
    cfg: dict,
    checkpoint_path: "Path | str",
    condition: str,
    output_dir: "Path | str",
    device: torch.device,
    n_save: int = 10,
) -> Path:
    """Evaluate one model under one condition on the full DIV2K validation set.

    Args:
        cfg:             Config dict (from YAML).
        checkpoint_path: Path to model checkpoint (.pth).
        condition:       Test condition string (see module docstring).
        output_dir:      Directory to save results CSV and SR images.
        device:          Torch device.
        n_save:          Number of example SR images to save (evenly spaced).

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

    ckpt = load_checkpoint(checkpoint_path, device)
    # Detect checkpoint type (single model vs GAN)
    if "g_state" in ckpt:
        model.generator.load_state_dict(ckpt["g_state"])
    elif "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    print(f"Loaded {model_name} from {checkpoint_path}")

    # --- Dataset: always use official validation LR for the base scale ---
    # For condition="x16": load x8 LR from X8/ so that _apply_condition's
    # downscale_x2 produces the correct x16-effective input.  Using the x16
    # config's scale (16) would load from X16/ and downscale_x2 would then
    # halve it again to x32-effective — producing SR at ~half HR size.
    dataset_scale = 8 if condition == "x16" else int(cfg["dataset"]["scale"])
    valid_ds = DIV2KDataset(
        root=Path(cfg["dataset"]["root"]),
        split="valid",
        scale=dataset_scale,
    )
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, num_workers=0)

    # --- Metrics ---
    metrics = ReferenceMetrics(device=device, use_lpips=True)

    save_every = max(1, len(valid_loader) // n_save)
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

        # Save LR | SR | HR comparison strip
        if i % save_every == 0:
            hr_bgr = tensor_to_bgr(hr)
            sr_bgr = tensor_to_bgr(sr)
            # Bicubic upsample LR to HR size for display only
            lr_up = torch.nn.functional.interpolate(
                lr, size=hr.shape[-2:], mode="bicubic", antialias=True
            ).clamp(0.0, 1.0)
            lr_bgr = tensor_to_bgr(lr_up)
            strip = np.concatenate([lr_bgr, sr_bgr, hr_bgr], axis=1)
            write_image_bgr(
                strip,
                img_dir / f"{i:04d}_{model_name}_{condition}.png",
            )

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
        ``condition``, ``output_dir``, ``device``, and ``n_save`` fields.
    """
    p = argparse.ArgumentParser(description="Evaluate an SR model on DIV2K validation")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--condition", required=True,
                   help="baseline_x8 | noise_10 | noise_25 | noise_50 | x16")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_save", type=int, default=10,
                   help="Number of SR images to save")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        condition=args.condition,
        output_dir=args.output_dir,
        device=device,
        n_save=args.n_save,
    )
