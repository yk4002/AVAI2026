#!/usr/bin/env python
# scripts/sweep.py
#
# Hyperparameter sweep: launch scripts/train.py once per value of a single
# hyperparameter, sequentially, each into its own runs/<model>/<name>/ folder.
#
# Examples:
#   # learning-rate pilots at a short budget (shortcut key 'lr' sets all LR keys)
#   python scripts/sweep.py --config configs/transformer_x8.yaml \
#       --param lr --values 1e-4 2e-4 3e-4 --total_iters 25000
#
#   # deep-unfolding unrolling-depth ablation
#   python scripts/sweep.py --config configs/deep_unfolding_x8.yaml \
#       --param model.n_iter --values 3 5 8 --total_iters 25000
#
#   # GAN adversarial-weight sweep
#   python scripts/sweep.py --config configs/gan_x8.yaml \
#       --param model.loss_weights.adversarial --values 0.001 0.005 0.01 --total_iters 25000

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _parse_args():
    p = argparse.ArgumentParser(
        description="Sweep one hyperparameter by launching train.py once per value."
    )
    p.add_argument("--config", required=True, help="Path to the base YAML config.")
    p.add_argument("--param", required=True,
                   help="Dotted config key (e.g. training.learning_rate, model.n_iter, "
                        "model.loss_weights.adversarial) or the shortcut 'lr' "
                        "(sets every learning-rate key, incl. the GAN's g/d).")
    p.add_argument("--values", nargs="+", required=True,
                   help="Values to try, one run each.")
    p.add_argument("--total_iters", type=int, default=None,
                   help="Override total_iters for every run (use a short budget for pilots).")
    p.add_argument("--name_prefix", default=None,
                   help="Run-name prefix (default: sweep_<param-leaf>).")
    p.add_argument("--save_val_images", action="store_true",
                   help="Pass --save_val_images to each run (save val LR|SR|HR strips "
                        "each validation; useful for monitoring GAN runs).")
    p.add_argument("--dry_run", action="store_true",
                   help="Print the commands without running them.")
    return p.parse_args()


def main():
    args = _parse_args()
    leaf = args.param.split(".")[-1]
    prefix = args.name_prefix or f"sweep_{leaf}"

    print(f"Sweep: {args.param} over {args.values} "
          f"(config={args.config}, total_iters={args.total_iters})")

    failures = []
    for val in args.values:
        name = f"{prefix}_{val}"
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"),
               "--config", args.config, "--name", name]
        if args.param == "lr":
            cmd += ["--lr", str(val)]
        else:
            cmd += ["--set", f"{args.param}={val}"]
        if args.total_iters is not None:
            cmd += ["--total_iters", str(args.total_iters)]
        if args.save_val_images:
            cmd += ["--save_val_images"]

        print("\n" + "=" * 72)
        print(f"RUN {name}:  " + " ".join(cmd))
        print("=" * 72, flush=True)

        if args.dry_run:
            continue
        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            print(f"[sweep] run '{name}' FAILED (exit {ret.returncode}); "
                  f"continuing to next value.", flush=True)
            failures.append(name)

    print("\n[sweep] done.")
    if failures:
        print("[sweep] failed runs: " + ", ".join(failures))
    print("Compare them with:  python scripts/compare_runs.py")


if __name__ == "__main__":
    main()
