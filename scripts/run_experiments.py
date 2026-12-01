#!/usr/bin/env python
# scripts/run_experiments.py
#
# Experiment runner: sweeps all three methods across all required conditions
# (Experiments A, B, C) and aggregates results into a summary table.

from __future__ import annotations

import argparse
import csv
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import yaml

from scripts.evaluate import evaluate


# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

ALL_METHODS = ["bicubic", "deep_unfolding", "gan", "swinir"]

ALL_CONDITIONS = [
    "x8",   # Experiment A
    "noise_5",        # Experiment B — low noise
    "noise_10",       # Experiment B — medium noise
    "noise_25",       # Experiment B — high noise
    "x16",            # Experiment C - x16 degradation
]

# Mapping method names to config files
METHOD_CONFIGS = {
    "deep_unfolding": "configs/deep_unfolding_x8.yaml",
    "gan":            "configs/gan_x8.yaml",
    "swinir":         "configs/swinir_x8.yaml",
}

# x16 has a unique config (different scale / patch size)
METHOD_CONFIGS_X16 = {
    "deep_unfolding": "configs/deep_unfolding_x16.yaml",
    "gan":            "configs/gan_x16.yaml",
    "swinir":         "configs/swinir_x16.yaml",
}


def _select_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _find_checkpoint(checkpoints_dir: Path, method: str, condition: str) -> Path:
    """Locate the checkpoint to evaluate for a given method and condition.

    Convention:
        x8 conditions → checkpoints/<method>_x8/
        x16 condition → checkpoints/<method>_x16/

    Checkpoint choice:
        PSNR-oriented methods (deep_unfolding, swinir) → best.pth
            (selected by validation PSNR; peak PSNR is the model we want).
            For SwinIR x8 (pretrained, not trained here) place the official
            weights at checkpoints/swinir_x8/best.pth; x16 best.pth comes from
            finetuning via configs/swinir_x16.yaml.
        GAN → latest.pth
            best.pth is selected by PSNR, which peaks at the END of the phase-1
            pixel pre-training, BEFORE adversarial fine-tuning. Using it would
            discard all the adversarial training and report the pre-trained
            SRResNet instead of the GAN. The final adversarial generator is
            latest.pth.
    """
    scale = "x16" if condition == "x16" else "x8"
    ckpt_dir = checkpoints_dir / f"{method}_{scale}"

    if method == "gan":
        preferred, fallback = ckpt_dir / "latest.pth", ckpt_dir / "best.pth"
    else:
        preferred, fallback = ckpt_dir / "best.pth", ckpt_dir / "latest.pth"

    if preferred.exists():
        return preferred
    if fallback.exists():
        print(f"  [WARN] {preferred.name} not found; using {fallback.name} "
              f"for {method}/{scale}")
        return fallback
    raise FileNotFoundError(
        f"No checkpoint found for {method}/{scale}.\n"
        f"Expected: {preferred}\n"
        f"Train the model:  python scripts/train.py --config {METHOD_CONFIGS[method]}"
    )


def _write_summary_csv(rows: list, path: Path) -> None:
    """Write the experiment summary table to a CSV file.

    Args:
        rows: List of dicts, each with keys ``method``, ``condition``,
              ``mean_psnr``, ``mean_ssim``, ``mean_lpips``, ``status``, ``error``.
        path: Destination CSV path; parent directory is created if absent.
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["method", "condition", "mean_psnr", "mean_ssim", "mean_lpips", "status", "error"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSummary table saved to: {path}")


def _aggregate_csv(csv_path: Path) -> dict:
    """Read a per-image results CSV and return mean metrics."""
    means = {}
    rows = []
    try:
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        return means
    for key in ("psnr", "ssim", "lpips"):
        vals = [float(r[key]) for r in rows if key in r and r[key] not in ("", "nan")]
        if vals:
            means[f"mean_{key}"] = sum(vals) / len(vals)
    return means


def run_all(
    methods: list,
    conditions: list,
    results_dir: Path,
    checkpoints_dir: Path,
    data_root: Path,
    device: torch.device,
) -> None:
    """Run all (method, condition) combinations and write a summary CSV."""
    summary_rows = []

    for method in methods:
        for condition in conditions:
            print(f"\n{'='*60}")
            print(f"  Method: {method}  |  Condition: {condition}")
            print(f"{'='*60}")

            if method == "bicubic":
                scale = 16 if condition == "x16" else 8
                cfg = {
                    "model": {"name": "bicubic", "scale": scale},
                    "dataset": {"root": str(data_root), "scale": scale},
                }
                ckpt_path = None
            else:
                config_path = (
                    METHOD_CONFIGS_X16[method] if condition == "x16" else METHOD_CONFIGS[method]
                )
                config_path = ROOT / config_path

                if not config_path.exists():
                    print(f"  [SKIP] Config not found: {config_path}")
                    summary_rows.append({
                        "method": method, "condition": condition,
                        "status": "SKIP", "error": f"config not found: {config_path}",
                        "mean_psnr": "", "mean_ssim": "", "mean_lpips": "",
                    })
                    continue

                with open(config_path) as f:
                    cfg = yaml.safe_load(f)

                cfg["dataset"]["root"] = str(data_root)

                try:
                    ckpt_path = _find_checkpoint(checkpoints_dir, method, condition)
                except FileNotFoundError as e:
                    print(f"  [SKIP] {e}")
                    summary_rows.append({
                        "method": method, "condition": condition,
                        "status": "SKIP", "error": str(e),
                        "mean_psnr": "", "mean_ssim": "", "mean_lpips": "",
                    })
                    continue

            output_dir = results_dir / method / condition

            try:
                csv_path = evaluate(
                    cfg=cfg,
                    checkpoint_path=ckpt_path,
                    condition=condition,
                    output_dir=output_dir,
                    device=device,
                )
                means = _aggregate_csv(csv_path)
                summary_rows.append({
                    "method": method, "condition": condition, "status": "OK",
                    "error": "",
                    **means,
                })


            except Exception as e:
                print(f"\n  [ERROR] Unexpected error for {method}/{condition}:")
                traceback.print_exc()
                summary_rows.append({
                    "method": method, "condition": condition,
                    "status": "ERROR", "error": str(e),
                    "mean_psnr": "", "mean_ssim": "", "mean_lpips": "",
                })

    _write_summary_csv(summary_rows, results_dir / "summary.csv")

    # Pretty-print the table to stdout
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    hdr = f"{'Method':<18} {'Condition':<16} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7} Status"
    print(hdr)
    print("-"*60)
    for r in summary_rows:
        psnr = f"{r['mean_psnr']:.3f}" if isinstance(r.get("mean_psnr"), float) else "-"
        ssim = f"{r['mean_ssim']:.4f}" if isinstance(r.get("mean_ssim"), float) else "-"
        lpips = f"{r['mean_lpips']:.4f}" if isinstance(r.get("mean_lpips"), float) else "-"
        print(f"{r['method']:<18} {r['condition']:<16} {psnr:>7} {ssim:>7} {lpips:>7} {r['status']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    """Parse command-line arguments for the experiment runner.

    Returns:
        Parsed :class:`argparse.Namespace` with ``results_dir``,
        ``checkpoints_dir``, ``data_root``, ``methods``, ``conditions``,
        ``methods`` and ``conditions`` fields.
    """
    p = argparse.ArgumentParser(description="Run all AVAI2026 SR experiments")
    p.add_argument("--results_dir", default="results",
                   help="Root directory for all outputs")
    p.add_argument("--checkpoints_dir", default="checkpoints",
                   help="Root directory containing per-model checkpoint subdirs")
    p.add_argument("--data_root", default="data",
                   help="Path to directory containing DIV2K_train_HR/, DIV2K_valid_HR/, etc.")
    p.add_argument("--methods", nargs="+", default=ALL_METHODS,
                   choices=ALL_METHODS, help="Which methods to evaluate")
    p.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS,
                   choices=ALL_CONDITIONS, help="Which conditions to run")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_all(
        methods=args.methods,
        conditions=args.conditions,
        results_dir=ROOT / args.results_dir,
        checkpoints_dir=ROOT / args.checkpoints_dir,
        data_root=ROOT / args.data_root,
        device=_select_device(),
    )
