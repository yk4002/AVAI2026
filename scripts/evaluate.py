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
    noise_precomputed: bool = False,
) -> tuple[torch.Tensor, int]:
    """Apply any test degradation not already present in the LR input.

    Returns:
        (lr_modified, actual_scale)  where actual_scale = 16 for x16, else 8.
    """
    if condition == "x8":
        return lr, 8

    if condition.startswith("noise_"):
        if noise_precomputed:
            return lr, 8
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


# Training still uses make_strip from src/utils/image.py for optional live
# validation previews. Evaluation saves SR-only images.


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
    # Final test-set noise evaluations use the pre-generated noisy LR folders.
    # The held-out train validation split has no pre-generated noise folders,
    # so it retains the existing on-the-fly noise path.
    noise_precomputed = condition.startswith("noise_") and split == "test"
    lr_directory = None
    if noise_precomputed:
        lr_directory = f"DIV2K_valid_LR_{condition}"
        noise_dir = Path(cfg["dataset"]["root"]) / lr_directory
        if not noise_dir.is_dir():
            raise FileNotFoundError(
                f"Precomputed noisy LR images not found: {noise_dir}\n"
                "Generate them with: python scripts/prepare_noise_lr.py --data_root "
                f"{cfg['dataset']['root']}"
            )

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
        elif "params" in ckpt:            # official SwinIR / KAIR checkpoint
            model.load_state_dict(ckpt["params"], strict=True)
        elif "params_ema" in ckpt:        # official SwinIR real-SR (EMA weights)
            model.load_state_dict(ckpt["params_ema"], strict=True)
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
        lr_directory=lr_directory,
    )
    valid_loader = DataLoader(eval_ds, batch_size=1, shuffle=False, num_workers=0)

    # --- Metrics ---
    metrics = ReferenceMetrics(device=device, use_lpips=True)

    rows = []
    csv_path = output_dir / "results.csv"

    for i, batch in enumerate(tqdm(valid_loader, desc=f"Eval {model_name}/{condition}")):
        lr = batch[0].to(device)
        hr = batch[1].to(device)

        # Apply any degradation not already represented by the dataset input.
        lr, actual_scale = _apply_condition(
            lr, condition, image_index=i, noise_precomputed=noise_precomputed
        )

        # Run model inference
        with torch.no_grad():
            sr = model.infer(lr, scale=actual_scale)

        result = _compute_image_metrics(sr, hr, metrics, actual_scale)
        result["image_index"] = i
        result["condition"] = condition
        result["model"] = model_name
        rows.append(result)

        # Save the model's SR output alone for every validation image.
        sr_bgr = tensor_to_bgr(sr)
        write_image_bgr(sr_bgr, img_dir / f"{i:04d}_{model_name}_{condition}_SR.png")

    # --- Write CSV ---
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        # Print mean metrics and save them alongside the CSV.
        summary_lines = []
        for key in ("psnr", "ssim", "lpips"):
            vals = [r[key] for r in rows if key in r]
            if vals:
                line = f"Mean {key.upper()}: {sum(vals)/len(vals):.4f}"
                print(f"  {line}")
                summary_lines.append(line)
        summary_path = output_dir / "results_summary.txt"
        with open(summary_path, "w") as f:
            f.write("\n".join(summary_lines) + "\n")
        print(f"Mean metrics saved to {summary_path}")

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
