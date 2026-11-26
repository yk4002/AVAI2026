#!/usr/bin/env python
# scripts/compare_runs.py
#
# Read-only: scan runs/<model>/*/train_log.csv and print a table of each run's
# best validation PSNR, ranked best-first. Trains nothing, changes nothing.
#
# Examples:
#   python scripts/compare_runs.py                 # all models
#   python scripts/compare_runs.py --model transformer

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _summarise(log_path: Path):
    """Return best val PSNR (+ step, SSIM) and last step from a train_log.csv."""
    best_psnr = best_step = best_ssim = None
    last_step = 0
    try:
        with open(log_path) as f:
            for r in csv.DictReader(f):
                try:
                    step = int(r["step"]) if r.get("step") else 0
                except ValueError:
                    step = 0
                last_step = max(last_step, step)
                v = r.get("val/psnr", "")
                if v not in ("", "nan"):
                    p = float(v)
                    if best_psnr is None or p > best_psnr:
                        best_psnr, best_step = p, step
                        s = r.get("val/ssim", "")
                        best_ssim = float(s) if s not in ("", "nan") else None
    except FileNotFoundError:
        return None
    return {
        "best_psnr": best_psnr, "best_step": best_step,
        "best_ssim": best_ssim, "last_step": last_step,
    }


def _parse_args():
    p = argparse.ArgumentParser(
        description="Rank training runs by best validation PSNR (read-only)."
    )
    p.add_argument("--runs_dir", default="runs",
                   help="Root runs directory (default: runs).")
    p.add_argument("--model", default=None,
                   help="Only this model subfolder (e.g. transformer). Default: all.")
    return p.parse_args()


def main():
    args = _parse_args()
    runs_root = ROOT / args.runs_dir
    if not runs_root.exists():
        print(f"No runs directory at {runs_root}")
        return

    if args.model:
        model_dirs = [runs_root / args.model]
    else:
        model_dirs = sorted(d for d in runs_root.iterdir() if d.is_dir())

    found_any = False
    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        rows = []
        for run_dir in sorted(d for d in model_dir.iterdir() if d.is_dir()):
            s = _summarise(run_dir / "train_log.csv")
            if s and s["best_psnr"] is not None:
                rows.append((run_dir.name, s))
        if not rows:
            continue
        found_any = True
        rows.sort(key=lambda kv: kv[1]["best_psnr"], reverse=True)

        print(f"\n=== {model_dir.name} ===")
        if model_dir.name == "gan":
            print("  NOTE: for the GAN, rank the FINAL model by LPIPS + visual "
                  "inspection, not PSNR (PSNR peaks in phase-1 pre-training).")
        print(f"{'run':<30} {'best_val_psnr':>13} {'ssim':>7} {'@step':>9} {'last_step':>10}")
        print("-" * 72)
        for name, s in rows:
            ssim = f"{s['best_ssim']:.4f}" if s["best_ssim"] is not None else "-"
            print(f"{name:<30} {s['best_psnr']:>13.3f} {ssim:>7} "
                  f"{s['best_step']:>9} {s['last_step']:>10}")

    if not found_any:
        print(f"No runs with a train_log.csv found under {runs_root}.")


if __name__ == "__main__":
    main()
