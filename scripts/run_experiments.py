#!/usr/bin/env python
# scripts/run_experiments.py
#
# Experiment runner: sweeps all three methods across all required conditions
# (Experiments A, B, C) and aggregates results into a summary table.
#
# Experiments:
#   A. Baseline at x8      — clean LR bicubic x8 on DIV2K validation.
#   B. Noise degradation   — LR + Gaussian noise at sigma = {10, 25, 50} / 255.
#   C. Further downscale   — x8 LR downscaled ×2 → model upscales x16.
#
# Each (method, condition) combination calls scripts/evaluate.py:evaluate().
# If a TODO in that function is unfinished, this script fails early with a
# clear NotImplementedError message pointing to the right file.
#
# Usage (run from AVAI2026 project root):
#   python scripts/run_experiments.py \
#       --results_dir results/ \
#       --checkpoints_dir checkpoints/ \
#       --data_root data/DIV2K \
#       [--methods deep_unfolding gan transformer] \
#       [--conditions baseline_x8 noise_10 noise_25 noise_50 x16]
#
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

ALL_METHODS = ["deep_unfolding", "gan", "transformer"]

ALL_CONDITIONS = [
    "baseline_x8",   # Experiment A
    "noise_10",       # Experiment B — low noise
    "noise_25",       # Experiment B — medium noise
    "noise_50",       # Experiment B — high noise
    "x16",            # Experiment C
]

# Map method name → config file
METHOD_CONFIGS = {
    "deep_unfolding": "configs/deep_unfolding_x8.yaml",
    "gan":            "configs/gan_x8.yaml",
    "transformer":    "configs/transformer_x8.yaml",
}

# For x16 conditions, use the x16 config (different scale / patch size)
METHOD_CONFIGS_X16 = {
    "deep_unfolding": "configs/deep_unfolding_x16.yaml",
    "gan":            "configs/gan_x16.yaml",
    "transformer":    "configs/transformer_x16.yaml",
}


def _select_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _find_checkpoint(checkpoints_dir: Path, method: str, condition: str) -> Path:
    """Locate the best checkpoint for a given method and condition.

    Convention:
        x8 conditions → checkpoints/<method>_x8/best.pth
        x16 condition → checkpoints/<method>_x16/best.pth
    """
    scale_suffix = "x16" if condition == "x16" else "x8"
    ckpt = checkpoints_dir / f"{method}_{scale_suffix}" / "best.pth"
    if not ckpt.exists():
        # Fallback to latest.pth
        ckpt_latest = ckpt.parent / "latest.pth"
        if ckpt_latest.exists():
            print(f"  [WARN] best.pth not found; using latest.pth for {method}/{scale_suffix}")
            return ckpt_latest
        raise FileNotFoundError(
            f"No checkpoint found for {method}/{scale_suffix}.\n"
            f"Expected: {ckpt}\n"
            f"Train the model first:  python scripts/train.py --config {METHOD_CONFIGS[method]}"
        )
    return ckpt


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
    n_save: int = 5,
) -> None:
    """Run all (method, condition) combinations and write a summary CSV."""
    summary_rows = []

    for method in methods:
        for condition in conditions:
            print(f"\n{'='*60}")
            print(f"  Method: {method}  |  Condition: {condition}")
            print(f"{'='*60}")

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

            # Override data root from CLI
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
                    n_save=n_save,
                )
                means = _aggregate_csv(csv_path)
                summary_rows.append({
                    "method": method, "condition": condition, "status": "OK",
                    "error": "",
                    **means,
                })

            except NotImplementedError as e:
                # A TODO(me) is unfinished — report clearly and continue
                print(f"\n  [FAIL] NotImplementedError: {e}")
                summary_rows.append({
                    "method": method, "condition": condition,
                    "status": "FAIL_TODO", "error": str(e),
                    "mean_psnr": "", "mean_ssim": "", "mean_lpips": "",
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
        and ``n_save`` fields.
    """
    p = argparse.ArgumentParser(description="Run all AVAI2026 SR experiments")
    p.add_argument("--results_dir", default="results",
                   help="Root directory for all outputs")
    p.add_argument("--checkpoints_dir", default="checkpoints",
                   help="Root directory containing per-model checkpoint subdirs")
    p.add_argument("--data_root", default="data/DIV2K",
                   help="Path to data/DIV2K directory")
    p.add_argument("--methods", nargs="+", default=ALL_METHODS,
                   choices=ALL_METHODS, help="Which methods to evaluate")
    p.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS,
                   choices=ALL_CONDITIONS, help="Which conditions to run")
    p.add_argument("--n_save", type=int, default=5,
                   help="Number of SR images to save per (method, condition)")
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
        n_save=args.n_save,
    )
