#!/usr/bin/env python
# scripts/train.py
#
# Generic training entry point for AVAI2026 SR experiments.
# Supports all three models (deep_unfolding, gan, transformer) via YAML configs.
#
# Usage (run from the AVAI2026 project root):
#   python scripts/train.py --config configs/gan_x8.yaml
#   python scripts/train.py --config configs/deep_unfolding_x8.yaml --device cpu
#
# To resume a run, set  training.resume: "checkpoints/<model>/latest.pth"  in
# the config (or pass --resume path/to/ckpt.pth on the command line).
#
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make project root importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.utils.seed import set_seed
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.log import Logger
from src.utils.image import tensor_to_bgr
from src.metrics.evaluate import ReferenceMetrics
from src.data.div2k import DIV2KDataset
from src.models import build_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _build_loaders(cfg: dict, model_name: str):
    """Build train and validation DataLoaders from config."""
    ds_cfg = cfg["dataset"]
    root = Path(ds_cfg["root"])
    scale = int(ds_cfg["scale"])

    # Deep unfolding generates LR on-the-fly; others use pre-downloaded LR images
    lr_gen = ds_cfg.get("lr_generation", "preloaded")

    # Degradation kwargs only relevant for online mode
    extra_kw = {}
    if lr_gen == "online":
        extra_kw = {
            "sigma_range": tuple(ds_cfg.get("sigma_range", [0.0, 0.098])),
            "iso_sigma_range": tuple(ds_cfg.get("iso_sigma_range", [0.7, 2.0])),
            "aniso_sigma_range": tuple(ds_cfg.get("aniso_sigma_range", [0.6, 3.2])),
            "motion_length_range": tuple(ds_cfg.get("motion_length_range", [3.0, 7.0])),
        }

    train_ds = DIV2KDataset(
        root=root,
        split="train",
        scale=scale,
        patch_size=int(ds_cfg.get("patch_size", 128)),
        patches_per_epoch=int(ds_cfg.get("patches_per_epoch", 4000)),
        lr_generation=lr_gen,
        **extra_kw,
    )
    valid_ds = DIV2KDataset(
        root=root,
        split="valid",
        scale=scale,
        lr_generation="preloaded",  # always use official LR for validation
    )

    tr_cfg = cfg["training"]
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(tr_cfg.get("num_workers", 4)),
        drop_last=True,
        pin_memory=(True),  # safe even without CUDA; no-op on CPU
        persistent_workers=(int(tr_cfg.get("num_workers", 4)) > 0),
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=1, shuffle=False, num_workers=0
    )
    return train_loader, valid_loader


@torch.no_grad()
def _validate(
    model: nn.Module,
    valid_loader: DataLoader,
    device: torch.device,
    scale: int,
    metrics: ReferenceMetrics,
) -> dict:
    """Run the full validation set and return mean PSNR and SSIM."""
    model.eval()
    total_psnr = total_ssim = 0.0
    n = 0

    for batch in tqdm(valid_loader, desc="Validation", leave=False):
        lr = batch[0].to(device)
        hr = batch[1].to(device)

        # All models implement infer(lr, scale) → SR clamped to [0,1]
        sr = model.infer(lr, scale=scale)

        sr_bgr = tensor_to_bgr(sr)
        hr_bgr = tensor_to_bgr(hr)
        result = metrics.compute(sr_bgr, hr_bgr, shave=scale)
        total_psnr += result["psnr"]
        total_ssim += result["ssim"]
        n += 1

    model.train()
    return {"val/psnr": total_psnr / max(n, 1), "val/ssim": total_ssim / max(n, 1)}


def _next_batch(loader_iter, loader):
    """Advance the iterator, resetting at epoch boundaries."""
    try:
        return next(loader_iter), loader_iter
    except StopIteration:
        new_iter = iter(loader)
        return next(new_iter), new_iter


# ---------------------------------------------------------------------------
# Standard training loop (deep_unfolding, transformer)
# ---------------------------------------------------------------------------

def _train_standard(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    logger: Logger,
) -> None:
    """Single-optimizer training loop for non-GAN models."""
    tr_cfg = cfg["training"]
    scale = int(cfg["dataset"]["scale"])

    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(tr_cfg["learning_rate"])
    )
    # LR scheduler (optional; only applied if configured)
    scheduler = None
    sched_cfg = tr_cfg.get("lr_scheduler")
    if sched_cfg and sched_cfg.get("type") == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(sched_cfg["step"]),
            gamma=float(sched_cfg.get("gamma", 0.5)),
        )

    amp_enabled = device.type == "cuda" and bool(tr_cfg.get("mixed_precision", True))
    scaler = torch.amp.GradScaler(enabled=amp_enabled)
    criterion = nn.L1Loss()
    metrics = ReferenceMetrics(device=device, use_lpips=False)

    ckpt_dir = Path(cfg["output"]["checkpoints"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    total_iters = int(tr_cfg["total_iters"])
    log_every = int(tr_cfg.get("log_every", 100))
    val_every = int(tr_cfg.get("val_every", 5000))
    save_every = int(tr_cfg.get("save_every", 10000))

    current_iter = 0
    best_psnr = float("-inf")
    running_loss = 0.0

    # Resume support
    resume = tr_cfg.get("resume") or cfg.get("resume")
    if resume:
        ckpt = load_checkpoint(resume, device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        if scheduler and "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        current_iter = int(ckpt.get("iter", 0))
        best_psnr = float(ckpt.get("best_psnr", float("-inf")))
        print(f"Resumed from {resume} at iter {current_iter} | best PSNR {best_psnr:.3f}")

    model.train()
    pbar = tqdm(total=total_iters, initial=current_iter, desc="Training")
    loader_iter = iter(train_loader)

    while current_iter < total_iters:
        batch, loader_iter = _next_batch(loader_iter, train_loader)

        lr_imgs = batch[0].to(device, non_blocking=True)
        hr_imgs = batch[1].to(device, non_blocking=True)

        # Deep unfolding batches include (kernel, sigma) at positions 2 and 3
        kernel = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
        sigma  = batch[3].to(device, non_blocking=True) if len(batch) > 3 else None

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            if kernel is not None:
                sr = model(lr_imgs, kernel, scale, sigma)
            else:
                sr = model(lr_imgs)
            loss = criterion(sr, hr_imgs)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if scheduler:
            scheduler.step()

        running_loss += float(loss.item())
        current_iter += 1
        pbar.update(1)

        if current_iter % log_every == 0:
            avg_loss = running_loss / log_every
            running_loss = 0.0
            logger.log(current_iter, {"train/loss": avg_loss,
                                      "train/lr": optimizer.param_groups[0]["lr"]})

        if current_iter % val_every == 0:
            val_metrics = _validate(model, valid_loader, device, scale, metrics)
            logger.log(current_iter, val_metrics)

            if val_metrics["val/psnr"] > best_psnr:
                best_psnr = val_metrics["val/psnr"]
                save_checkpoint(ckpt_dir / "best.pth", {
                    "iter": current_iter, "best_psnr": best_psnr,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler else None,
                    "config": cfg,
                })
                print(f"  → new best PSNR {best_psnr:.3f} dB — saved best.pth")

        if current_iter % save_every == 0:
            save_checkpoint(ckpt_dir / "latest.pth", {
                "iter": current_iter, "best_psnr": best_psnr,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler else None,
                "config": cfg,
            })

    # Final save
    save_checkpoint(ckpt_dir / "latest.pth", {
        "iter": current_iter, "best_psnr": best_psnr,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "config": cfg,
    })
    pbar.close()
    print(f"\nTraining complete at iter {current_iter} | best PSNR {best_psnr:.3f} dB")


# ---------------------------------------------------------------------------
# GAN training loop
# ---------------------------------------------------------------------------

def _train_gan(
    model,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    logger: Logger,
) -> None:
    """Two-optimizer GAN training loop.

    The model (GANModel) exposes:
        model.generator      — trained with opt_g
        model.discriminator  — trained with opt_d
        model.discriminator_step(real, fake_detached)  — TODO(me)
        model.generator_step(sr, hr)                   — TODO(me)

    The train loop provides all the plumbing; model TODOs implement the losses.
    """
    tr_cfg = cfg["training"]
    scale = int(cfg["dataset"]["scale"])

    opt_g = torch.optim.Adam(
        model.generator.parameters(), lr=float(tr_cfg["g_learning_rate"])
    )
    opt_d = torch.optim.Adam(
        model.discriminator.parameters(), lr=float(tr_cfg["d_learning_rate"])
    )

    amp_enabled = device.type == "cuda" and bool(tr_cfg.get("mixed_precision", True))
    # One scaler shared between both optimizers; update() called once per iter
    scaler = torch.amp.GradScaler(enabled=amp_enabled)

    metrics = ReferenceMetrics(device=device, use_lpips=False)
    ckpt_dir = Path(cfg["output"]["checkpoints"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    total_iters = int(tr_cfg["total_iters"])
    log_every = int(tr_cfg.get("log_every", 100))
    val_every = int(tr_cfg.get("val_every", 5000))
    save_every = int(tr_cfg.get("save_every", 10000))

    current_iter = 0
    best_psnr = float("-inf")
    running_g = running_d = 0.0

    # Resume
    resume = tr_cfg.get("resume")
    if resume:
        ckpt = load_checkpoint(resume, device)
        if "g_state" in ckpt:
            model.generator.load_state_dict(ckpt["g_state"])
        if "d_state" in ckpt:
            model.discriminator.load_state_dict(ckpt["d_state"])
        if "g_optimizer" in ckpt:
            opt_g.load_state_dict(ckpt["g_optimizer"])
        if "d_optimizer" in ckpt:
            opt_d.load_state_dict(ckpt["d_optimizer"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        current_iter = int(ckpt.get("iter", 0))
        best_psnr = float(ckpt.get("best_psnr", float("-inf")))
        print(f"Resumed from {resume} at iter {current_iter}")

    model.train()
    pbar = tqdm(total=total_iters, initial=current_iter, desc="GAN Training")
    loader_iter = iter(train_loader)

    while current_iter < total_iters:
        batch, loader_iter = _next_batch(loader_iter, train_loader)
        lr_imgs = batch[0].to(device, non_blocking=True)
        hr_imgs = batch[1].to(device, non_blocking=True)

        # ---- Discriminator step ----------------------------------------
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            with torch.no_grad():
                sr_for_d = model.generator(lr_imgs)
            # model.discriminator_step is TODO(me) — raises NotImplementedError
            # until you implement it. The train loop is otherwise complete.
            d_loss = model.discriminator_step(hr_imgs, sr_for_d.detach())
        scaler.scale(d_loss).backward()
        scaler.step(opt_d)

        # ---- Generator step --------------------------------------------
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            sr = model.generator(lr_imgs)
            # model.generator_step is TODO(me)
            g_loss = model.generator_step(sr, hr_imgs)
        scaler.scale(g_loss).backward()
        scaler.step(opt_g)

        # Update scaler once per iteration (after both backward passes)
        scaler.update()

        running_g += float(g_loss.item())
        running_d += float(d_loss.item())
        current_iter += 1
        pbar.update(1)

        if current_iter % log_every == 0:
            logger.log(current_iter, {
                "train/g_loss": running_g / log_every,
                "train/d_loss": running_d / log_every,
                "train/g_lr": opt_g.param_groups[0]["lr"],
            })
            running_g = running_d = 0.0

        if current_iter % val_every == 0:
            val_metrics = _validate(model, valid_loader, device, scale, metrics)
            logger.log(current_iter, val_metrics)

            if val_metrics["val/psnr"] > best_psnr:
                best_psnr = val_metrics["val/psnr"]
                save_checkpoint(ckpt_dir / "best.pth", {
                    "iter": current_iter, "best_psnr": best_psnr,
                    "g_state": model.generator.state_dict(),
                    "d_state": model.discriminator.state_dict(),
                    "g_optimizer": opt_g.state_dict(),
                    "d_optimizer": opt_d.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "config": cfg,
                })
                print(f"  → new best PSNR {best_psnr:.3f} dB — saved best.pth")

        if current_iter % save_every == 0:
            save_checkpoint(ckpt_dir / "latest.pth", {
                "iter": current_iter, "best_psnr": best_psnr,
                "g_state": model.generator.state_dict(),
                "d_state": model.discriminator.state_dict(),
                "g_optimizer": opt_g.state_dict(),
                "d_optimizer": opt_d.state_dict(),
                "scaler_state": scaler.state_dict(),
                "config": cfg,
            })

    save_checkpoint(ckpt_dir / "latest.pth", {
        "iter": current_iter, "best_psnr": best_psnr,
        "g_state": model.generator.state_dict(),
        "d_state": model.discriminator.state_dict(),
        "g_optimizer": opt_g.state_dict(),
        "d_optimizer": opt_d.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": cfg,
    })
    pbar.close()
    print(f"\nGAN training complete at iter {current_iter} | best PSNR {best_psnr:.3f} dB")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Train an SR model for AVAI2026")
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--device", default=None,
                   help="Override device from config (cuda / cpu / auto)")
    p.add_argument("--resume", default=None,
                   help="Path to checkpoint to resume from")
    return p.parse_args()


def select_device(device_str: str) -> torch.device:
    if device_str in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if device_str == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def main():
    args = _parse_args()
    cfg = _load_yaml(args.config)

    # CLI device overrides config device
    device_str = args.device or cfg["training"].get("device", "cuda")
    device = select_device(device_str)
    print(f"Using device: {device}")

    # Override resume from CLI if provided
    if args.resume:
        cfg["training"]["resume"] = args.resume

    set_seed(int(cfg["training"].get("seed", 42)))

    log_dir = Path(cfg["output"]["logs"])
    logger = Logger(log_dir)
    logger.log(0, {"event": "training_start", "config": str(args.config)})

    model_name = cfg["model"]["name"]

    # Inject scale into model config so from_config() can use it
    if "scale" not in cfg["model"]:
        cfg["model"]["scale"] = cfg["dataset"]["scale"]

    model = build_model(model_name, cfg["model"]).to(device)
    print(f"Model: {model_name} | scale x{cfg['dataset']['scale']}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    train_loader, valid_loader = _build_loaders(cfg, model_name)

    if model_name == "gan":
        _train_gan(model, train_loader, valid_loader, cfg, device, logger)
    else:
        _train_standard(model, train_loader, valid_loader, cfg, device, logger)


if __name__ == "__main__":
    main()
