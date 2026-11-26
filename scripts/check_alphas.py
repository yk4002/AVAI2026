#!/usr/bin/env python
# scripts/check_alphas.py
#
# Print the learned per-iteration step sizes sigmoid(alpha_k) of a trained
# Deep Unfolding checkpoint.
#
# Why: the "soul" of algorithm unrolling is the data-consistency (gradient) step.
# If the learned step sizes collapse to ~0, that step is being ignored and the
# model has degenerated into a plain cascade of denoisers (a CNN in disguise).
# Non-trivial step sizes mean the data term is actually contributing, i.e. it is
# genuinely unfolding.
#
# Usage:
#   python scripts/check_alphas.py --checkpoint checkpoints/deep_unfolding_x8/best.pth

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.utils.checkpoint import load_checkpoint


def _parse_args():
    p = argparse.ArgumentParser(
        description="Inspect the learned step sizes of a Deep Unfolding checkpoint."
    )
    p.add_argument("--checkpoint", required=True,
                   help="Path to a deep_unfolding .pth checkpoint.")
    return p.parse_args()


def main():
    args = _parse_args()
    ckpt = load_checkpoint(args.checkpoint, torch.device("cpu"))
    state = ckpt.get("model_state", ckpt)

    if "alphas" not in state:
        print("No 'alphas' parameter found — is this a deep_unfolding checkpoint?")
        candidates = [k for k in state if "alpha" in k.lower()]
        if candidates:
            print("Candidate keys:", candidates)
        return

    alphas = state["alphas"].float()
    steps = torch.sigmoid(alphas)

    print(f"Checkpoint      : {args.checkpoint}")
    print(f"raw alphas      : {[round(a, 4) for a in alphas.tolist()]}")
    print(f"sigmoid(alphas) : {[round(s, 4) for s in steps.tolist()]}")
    print(f"mean step size  : {steps.mean().item():.4f}")

    if steps.max().item() < 0.02:
        print("\n[!] All step sizes ~0 -> data term ignored; the model behaves "
              "like a denoiser cascade, not genuine unfolding.")
    else:
        print("\n[OK] Non-trivial step sizes -> the data-consistency step is "
              "active (genuine unfolding).")


if __name__ == "__main__":
    main()
