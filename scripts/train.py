#!/usr/bin/env python
# scripts/train.py
#
# Generic training entry point for AVAI2026 SR experiments.
# Supports all three models (deep_unfolding, gan, transformer) via YAML configs.

from __future__ import annotations

import argparse
import csv
import shutil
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
# Helper functions
# ---------------------------------------------------------------------------

def _load_yaml(path: str) -> dict:
    """Load config file and return it as a plain dict.

    Args:
        path: Path to the YAML  file.

    Returns:
        Parsed config as a nested dict.
    """
    with open(path) as f:
        return yaml.safe_load(f)


def _build_loaders(cfg: dict):
    """Build train and validation DataLoaders from config."""
    ds_cfg = cfg["dataset"]
    root = Path(ds_cfg["root"])
    scale = int(ds_cfg["scale"])

    train_ds = DIV2KDataset(
        root=root,
        split="train",
        scale=scale,
        patch_size=int(ds_cfg.get("patch_size", 128)),
        patches_per_epoch=int(ds_cfg.get("patches_per_epoch", 4000)),
    )
    valid_ds = DIV2KDataset(
        root=root,
        split="valid",
        scale=scale,
    )

    tr_cfg = cfg["training"]
    num_workers = int(tr_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=1, shuffle=False, num_workers=0
    )
    return train_loader, valid_loader


#validation function
@torch.no_grad()
def _validate(
    model: nn.Module,
    valid_loader: DataLoader,
    device: torch.device,
    scale: int,
    metrics: ReferenceMetrics,
    criterion=None,
) -> dict:
    """Run the full validation set and return mean loss (if criterion given), PSNR, and SSIM."""
    model.eval()
    total_loss = total_psnr = total_ssim = 0.0
    n = 0

    for batch in tqdm(valid_loader, desc="Validation", leave=False):
        lr = batch[0].to(device)
        hr = batch[1].to(device)

        sr = model.infer(lr, scale=scale) #each model has an inference function

        if criterion is not None:
            total_loss += criterion(sr, hr).item()

        #convert the sr tensors to bgr formats
        sr_bgr = tensor_to_bgr(sr)
        hr_bgr = tensor_to_bgr(hr)
        result = metrics.compute(sr_bgr, hr_bgr, shave=scale)
        total_psnr += result["psnr"]
        total_ssim += result["ssim"]
        n += 1

    model.train() #set back to training mode

    #caclulate the mean
    out = {
        "val/psnr": total_psnr / max(n, 1),
        "val/ssim": total_ssim / max(n, 1),
    }
    if criterion is not None:
        out["val/loss"] = total_loss / max(n, 1)
    return out


def _next_batch(loader_iter, loader):
    """Advance the iterator, resetting at epoch boundaries."""
    try:
        return next(loader_iter), loader_iter
    except StopIteration:
        new_iter = iter(loader)
        return next(new_iter), new_iter


# ---------------------------------------------------------------------------
# Standard training loop used for the deep unfolding and transformer methods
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
    use_grad_clip = cfg["model"]["name"] == "transformer"

    #adam optimiser used
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(tr_cfg["learning_rate"])
    )
    # LR scheduler (optional; only applied if configured?)
    scheduler = None
    sched_cfg = tr_cfg.get("lr_scheduler")
    if sched_cfg and sched_cfg.get("type") == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(sched_cfg["step"]),
            gamma=float(sched_cfg.get("gamma", 0.5)),
        )

    amp_enabled = device.type == "cuda" and bool(tr_cfg.get("mixed_precision", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    criterion = nn.L1Loss() #used for both GAN and Transformer
    metrics = ReferenceMetrics(device=device, use_lpips=False)

    ckpt_dir = Path(cfg["output"]["checkpoints"])

    #load sval, log and save info from the config
    total_iters = int(tr_cfg["total_iters"])
    log_every = int(tr_cfg.get("log_every", 100))
    val_every = int(tr_cfg.get("val_every", 5000))
    save_every = int(tr_cfg.get("save_every", 10000))

    #initialise values
    current_iter = 0
    best_psnr = float("-inf")
    running_loss = 0.0

    #code to resume training from latest checkpoint if it gets interrupted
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



    model.train() #set to train mode
    pbar = tqdm(total=total_iters, initial=current_iter, desc="Training")
    loader_iter = iter(train_loader)

    while current_iter < total_iters:
        batch, loader_iter = _next_batch(loader_iter, train_loader)

        lr_imgs = batch[0].to(device, non_blocking=True)
        hr_imgs = batch[1].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            sr = model(lr_imgs)
            loss = criterion(sr, hr_imgs)
            if current_iter < 5:
                print(f"iter {current_iter}: loss={loss.item():.4f} "
                f"sr[min={sr.min():.2f} max={sr.max():.2f} mean={sr.mean():.2f}]")

        scaler.scale(loss).backward()
        if use_grad_clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if scheduler:
            scheduler.step()

        running_loss += float(loss.item())
        current_iter += 1
        pbar.update(1)

        #logging
        if current_iter % log_every == 0:
            avg_loss = running_loss / log_every
            running_loss = 0.0
            logger.log(current_iter, {"train/loss": avg_loss})

        #validating
        if current_iter % val_every == 0:
            val_metrics = _validate(model, valid_loader, device, scale, metrics, criterion)
            logger.log(current_iter, val_metrics)

            #updating the pth file if we find a better one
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

        #saving checkpoints
        if current_iter % save_every == 0:
            save_checkpoint(ckpt_dir / "latest.pth", {
                "iter": current_iter, "best_psnr": best_psnr,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler else None,
                "config": cfg,
            })



    # Final save of the pth file after training is done (check that the best possible pth is used)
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
# Training function for GAN model specifically including dicriminator-generator training
# ---------------------------------------------------------------------------

def _train_gan(
    model,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    logger: Logger,
) -> None:
    """Two-phase GAN training: pixel pre-training then adversarial fine-tuning.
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
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    pixel_criterion = nn.L1Loss()
    metrics = ReferenceMetrics(device=device, use_lpips=False)
    ckpt_dir = Path(cfg["output"]["checkpoints"])

    total_iters = int(tr_cfg["total_iters"])
    # Default: 70 % pre-training, 30 % adversarial (approximates the paper's 10:1 ratio
    # under a reduced total budget)
    pretrain_iters = int(tr_cfg.get("pretrain_iters", int(total_iters * 0.7)))
    log_every  = int(tr_cfg.get("log_every",  100))
    val_every  = int(tr_cfg.get("val_every",  5000))
    save_every = int(tr_cfg.get("save_every", 10000))

    current_iter = 0
    best_psnr    = float("-inf")
    running_g    = running_d = 0.0

    resume = tr_cfg.get("resume")
    if resume:
        ckpt = load_checkpoint(resume, device)
        if "g_state"    in ckpt: model.generator.load_state_dict(ckpt["g_state"])
        if "d_state"    in ckpt: model.discriminator.load_state_dict(ckpt["d_state"])
        if "g_optimizer" in ckpt: opt_g.load_state_dict(ckpt["g_optimizer"])
        if "d_optimizer" in ckpt: opt_d.load_state_dict(ckpt["d_optimizer"])
        if "scaler_state" in ckpt: scaler.load_state_dict(ckpt["scaler_state"])
        current_iter = int(ckpt.get("iter", 0))
        best_psnr    = float(ckpt.get("best_psnr", float("-inf")))
        print(f"Resumed from {resume} at iter {current_iter}")

    def _save_ckpt(path: Path) -> None:
        save_checkpoint(path, {
            "iter": current_iter, "best_psnr": best_psnr,
            "g_state":     model.generator.state_dict(),
            "d_state":     model.discriminator.state_dict(),
            "g_optimizer": opt_g.state_dict(),
            "d_optimizer": opt_d.state_dict(),
            "scaler_state": scaler.state_dict(),
            "config": cfg,
        })

    model.train()
    pbar = tqdm(total=total_iters, initial=current_iter, desc="GAN Training")
    loader_iter = iter(train_loader)


    # ------------------------------------------------------------------
    # Phase 1: pixel pre-training — generator only, pure L1 loss
    # ------------------------------------------------------------------
    if current_iter < pretrain_iters:
        pbar.set_description(f"Phase 1 — pixel pre-training (0→{pretrain_iters})")
        while current_iter < pretrain_iters:
            batch, loader_iter = _next_batch(loader_iter, train_loader)
            lr_imgs = batch[0].to(device, non_blocking=True)
            hr_imgs = batch[1].to(device, non_blocking=True)

            opt_g.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                sr     = model.generator(lr_imgs)
                g_loss = pixel_criterion(sr, hr_imgs)
            scaler.scale(g_loss).backward()
            scaler.step(opt_g)
            scaler.update()

            running_g    += float(g_loss.item())
            current_iter += 1
            pbar.update(1)

            if current_iter % log_every == 0:
                logger.log(current_iter, {
                    "train/g_loss": running_g / log_every,
                    "train/g_lr":   opt_g.param_groups[0]["lr"],
                })
                running_g = 0.0

            if current_iter % val_every == 0:
                val_metrics = _validate(model, valid_loader, device, scale, metrics)
                logger.log(current_iter, val_metrics)
                if val_metrics["val/psnr"] > best_psnr:
                    best_psnr = val_metrics["val/psnr"]
                    _save_ckpt(ckpt_dir / "best.pth")
                    print(f"  → new best PSNR {best_psnr:.3f} dB — saved best.pth")

            if current_iter % save_every == 0:
                _save_ckpt(ckpt_dir / "latest.pth")

        print(f"\nPhase 1 complete at iter {current_iter} | best PSNR {best_psnr:.3f} dB")

    # ------------------------------------------------------------------
    # Phase 2: adversarial fine-tuning — discriminator + generator
    # ------------------------------------------------------------------
    pbar.set_description(f"Phase 2 — adversarial fine-tuning ({pretrain_iters}→{total_iters})")
    running_g = running_d = 0.0

    while current_iter < total_iters:
        batch, loader_iter = _next_batch(loader_iter, train_loader)
        lr_imgs = batch[0].to(device, non_blocking=True)
        hr_imgs = batch[1].to(device, non_blocking=True)

        # D step
        opt_d.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            with torch.no_grad():
                sr_for_d = model.generator(lr_imgs)
            d_loss = model.discriminator_step(hr_imgs, sr_for_d)
        scaler.scale(d_loss).backward()
        scaler.step(opt_d)

        # G step (pixel + perceptual + adversarial)
        opt_g.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            sr     = model.generator(lr_imgs)
            g_loss = model.generator_step(sr, hr_imgs)
        scaler.scale(g_loss).backward()
        scaler.step(opt_g)

        scaler.update()

        running_g    += float(g_loss.item())
        running_d    += float(d_loss.item())
        current_iter += 1
        pbar.update(1)

        if current_iter % log_every == 0:
            logger.log(current_iter, {
                "train/g_loss": running_g / log_every,
                "train/d_loss": running_d / log_every,
                "train/g_lr":   opt_g.param_groups[0]["lr"],
            })
            running_g = running_d = 0.0

        if current_iter % val_every == 0:
            val_metrics = _validate(model, valid_loader, device, scale, metrics)
            logger.log(current_iter, val_metrics)
            if val_metrics["val/psnr"] > best_psnr:
                best_psnr = val_metrics["val/psnr"]
                _save_ckpt(ckpt_dir / "best.pth")
                print(f"  → new best PSNR {best_psnr:.3f} dB — saved best.pth")

        if current_iter % save_every == 0:
            _save_ckpt(ckpt_dir / "latest.pth")

    _save_ckpt(ckpt_dir / "latest.pth")
    pbar.close()
    print(f"\nGAN training complete at iter {current_iter} | best PSNR {best_psnr:.3f} dB")




def _save_loss_plot(log_path: Path, out_path: Path, is_gan: bool) -> None:
    """Read train_log.csv and save a loss + PSNR plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    try:
        with open(log_path) as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        return

    def _series(key):
        iters, vals = [], []
        for r in rows:
            if r.get(key, "") not in ("", "nan"):
                iters.append(int(r["step"]))
                vals.append(float(r[key]))
        return iters, vals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(out_path.parent.name)

    if is_gan:
        gi, gv = _series("train/g_loss")
        di, dv = _series("train/d_loss")
        ax1.plot(gi, gv, label="G loss", color="tab:blue", alpha=0.7, linewidth=0.8)
        ax1.plot(di, dv, label="D loss", color="tab:orange", alpha=0.7, linewidth=0.8)
        ax1.set_ylabel("Loss")
    else:
        ti, tv = _series("train/loss")
        vi, vv = _series("val/loss")
        ax1.plot(ti, tv, label="Train loss", color="tab:blue", alpha=0.7, linewidth=0.8)
        if vi:
            ax1.plot(vi, vv, label="Val loss", color="tab:orange", linewidth=1.5)
        ax1.set_ylabel("L1 Loss")

    ax1.set_xlabel("Iteration")
    ax1.legend(loc="upper right")

    pi, pv = _series("val/psnr")
    if pi:
        ax2.plot(pi, pv, color="tab:green", linewidth=2)
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("PSNR (dB)")
    ax2.set_title("Val PSNR")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  → loss plot saved to {out_path}")


def _parse_args():
    """Parse command-line arguments for the training entry point.

    Returns:
        Parsed :class:`argparse.Namespace` with ``config``, ``name``,
        and ``resume`` fields.
    """
    p = argparse.ArgumentParser(description="Train an SR model for AVAI2026")
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--name", default=None,
                   help="Run name — all outputs go to runs/<name>/")
    p.add_argument("--resume", default=None,
                   help="Path to checkpoint to resume from")
    return p.parse_args()


def main():
    """Entry point: load config, build model and data loaders, run training."""
    args = _parse_args()
    cfg = _load_yaml(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    # Named run: redirect all outputs to runs/<name>/
    if args.name:
        run_dir = ROOT / "runs" / cfg["model"]["name"] / args.name
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg["output"]["checkpoints"] = str(run_dir)
        cfg["output"]["logs"] = str(run_dir)
        # Save a copy of the config so the run is self-documenting
        shutil.copy(args.config, run_dir / "config.yaml")
        print(f"Run directory: {run_dir}")

    # Override resume from CLI if provided
    if args.resume:
        cfg["training"]["resume"] = args.resume

    set_seed(int(cfg["training"].get("seed", 42))) #reproducability

    log_dir = Path(cfg["output"]["logs"])
    is_gan = cfg["model"]["name"] == "gan"
    if is_gan:
        _log_fields = ["train/g_loss", "train/d_loss", "train/g_lr", "val/loss", "val/psnr", "val/ssim"]
    else:
        _log_fields = ["train/loss", "val/loss", "val/psnr", "val/ssim"]
    logger = Logger(log_dir, fields=_log_fields)
    print(f"Training started — config: {args.config}")

    model_name = cfg["model"]["name"]

    # Inject scale into model config so from_config() can use it
    if "scale" not in cfg["model"]:
        cfg["model"]["scale"] = cfg["dataset"]["scale"]

    model = build_model(model_name, cfg["model"]).to(device)
    print(f"Model: {model_name} | scale x{cfg['dataset']['scale']}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    train_loader, valid_loader = _build_loaders(cfg)

    #train based on which model we have
    if model_name == "gan":
        _train_gan(model, train_loader, valid_loader, cfg, device, logger)
    else:
        _train_standard(model, train_loader, valid_loader, cfg, device, logger)

    # Generate loss plot into the run directory
    log_csv = Path(cfg["output"]["logs"]) / "train_log.csv"
    plot_path = Path(cfg["output"]["logs"]) / "loss_plot.png"
    _save_loss_plot(log_csv, plot_path, is_gan=is_gan)


if __name__ == "__main__":
    main()
