#!/usr/bin/env python
# scripts/overfit_test.py
#
# Sanity check: can the model overfit a SINGLE fixed (lr, hr) batch?
# If loss drops to ~0, the architecture + gradient flow are correct and any
# real-training stagnation is an LR / schedule / data issue. If it plateaus,
# there is a genuine architecture or wiring bug.
#DELETE EVENTUALLY
#
# Usage: python scripts/overfit_test.py --config configs/transformer_x8.yaml

from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import yaml

from src.data.div2k import DIV2KDataset
from src.models import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--lr", type=float, default=2e-4)
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "scale" not in cfg["model"]:
        cfg["model"]["scale"] = cfg["dataset"]["scale"]
    model = build_model(cfg["model"]["name"], cfg["model"]).to(device)
    model.train()

    # Grab ONE fixed training batch and reuse it every iteration.
    ds_cfg = cfg["dataset"]
    ds = DIV2KDataset(
        root=Path(ds_cfg["root"]), split="train",
        scale=int(ds_cfg["scale"]),
        patch_size=int(ds_cfg.get("patch_size", 128)),
        patches_per_epoch=4,
    )
    lr0, hr0 = ds[0]
    lr0 = lr0.unsqueeze(0).to(device)
    hr0 = hr0.unsqueeze(0).to(device)
    print(f"LR patch {tuple(lr0.shape)}  HR patch {tuple(hr0.shape)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.L1Loss()

    for it in range(1, args.iters + 1):
        opt.zero_grad(set_to_none=True)
        sr = model(lr0)
        loss = crit(sr, hr0)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it == 1 or it % 25 == 0:
            print(f"iter {it:4d}  loss={loss.item():.5f}")

    print("\nIf loss fell toward ~0.005 or below, the model CAN learn "
          "(architecture + gradients are fine).\nIf it stalled near the "
          "bicubic level (~0.05), there is a real wiring/gradient bug.")


if __name__ == "__main__":
    main()
