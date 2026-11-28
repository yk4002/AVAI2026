#!/usr/bin/env python
# scripts/train.py
#
# Generic training entry point for AVAI2026 SR experiments.
# Supports all three models (deep_unfolding, gan, swinir) via YAML configs.

from __future__ import annotations

import argparse
import csv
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
from src.utils.image import tensor_to_bgr, write_image_bgr, make_strip
from src.metrics.evaluate import ReferenceMetrics
from src.data.div2k import DIV2KDataset
from src.models import build_model


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _load_yaml(path: str) -> dict:
    """Load config file and return it as a plain dict.

    Args:
        path: Path to the YAML file.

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

    val_count = int(ds_cfg.get("val_count", 25))
    val_seed = int(ds_cfg.get("val_seed", 42))

    train_ds = DIV2KDataset(
        root=root,
        split="train",
        scale=scale,
        patch_size=int(ds_cfg.get("patch_size", 128)),
        patches_per_epoch=int(ds_cfg.get("patches_per_epoch", 4000)),
        val_count=val_count,
        val_seed=val_seed,
    )
    # Validation = fixed subset held out from the DIV2K *train* images.
    # Used only for checkpoint selection; the DIV2K valid set stays untouched
    # as the test set (see scripts/evaluate.py).
    valid_ds = DIV2KDataset(
        root=root,
        split="val",
        scale=scale,
        val_count=val_count,
        val_seed=val_seed,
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
    save_dir=None,
) -> dict:
    """Run the full validation set and return mean loss (if criterion given), PSNR, and SSIM.

    If *save_dir* is given, also write an LR|SR|HR strip per validation image
    (overwriting the previous validation's files) for live visual monitoring.
    """
    model.eval()
    total_loss = total_psnr = total_ssim = total_lpips = 0.0
    n = 0
    has_lpips = False

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for i, batch in enumerate(tqdm(valid_loader, desc="Validation", leave=False)):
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
        if "lpips" in result:
            total_lpips += result["lpips"]
            has_lpips = True
        n += 1

        # Optional: save an LR|SR|HR strip for live visual monitoring. Overwrites
        # each validation so the latest outputs are always there
        if save_dir is not None:
            lr_up = torch.nn.functional.interpolate(
                lr, size=hr.shape[-2:], mode="bicubic", antialias=True
            ).clamp(0.0, 1.0)
            strip = make_strip(tensor_to_bgr(lr_up), sr_bgr, hr_bgr)
            write_image_bgr(strip, save_dir / f"{i:04d}.png")

    model.train() #set back to training mode

    #calculate the mean
    out = {
        "val/psnr": total_psnr / max(n, 1),
        "val/ssim": total_ssim / max(n, 1),
    }
    if has_lpips:
        out["val/lpips"] = total_lpips / max(n, 1)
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


def _resolve_lr_step(sched_cfg: dict, total_iters: int) -> int:
    """Resolve  StepLR step_size.

    Prefer ``step_fraction`` (× total_iters) so  decay point scales with the
    budget — including --total_iters overrides — e.g. 0.5 halves the LR at the
    midpoint. Falls back to an absolute ``step`` if ``step_fraction`` is absent.
    """
    if "step_fraction" in sched_cfg:
        return max(1, int(float(sched_cfg["step_fraction"]) * total_iters))
    return int(sched_cfg["step"])


def _resolve_interval(tr_cfg: dict, total_iters: int, name: str,
                      default_div: int, floor: int) -> int:
    """Resolve a logging / validation / checkpoint interval (in iterations).

    So these scale with the budget (including ``--total_iters`` overrides) instead
    of being hand-swapped between pilot and final runs. Priority:

    1. an explicit absolute ``<name>_every`` (back-compat / ``--set`` override), else
    2. ``total_iters // <name>_div`` (divisor from config, default ``default_div``).

    Always clamped to at least ``floor`` and at most ``total_iters`` (never 0), so it
    fires at least once even on very short runs — e.g. this prevents validation from
    never running when ``val_every`` would otherwise exceed a short pilot's length.
    """
    abs_val = tr_cfg.get(f"{name}_every")
    if abs_val is not None:
        interval = int(abs_val)
    else:
        div = max(int(tr_cfg.get(f"{name}_div", default_div)), 1)
        interval = total_iters // div
    # Clamp: >= floor (but never above total_iters) and <= total_iters; min 1.
    return max(min(interval, total_iters), min(floor, total_iters), 1)


# ---------------------------------------------------------------------------
# Standard training loop used for the deep unfolding and SwinIR methods
# ---------------------------------------------------------------------------

def _train_standard(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    logger: Logger,
    val_save_dir=None,
) -> None:
    """Single-optimizer training loop for non-GAN models."""
    tr_cfg = cfg["training"]
    scale = int(cfg["dataset"]["scale"])

    #adam optimiser
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(tr_cfg["learning_rate"])
    )
    # LR scheduler (optional; only applied if configured?)
    scheduler = None
    sched_cfg = tr_cfg.get("lr_scheduler")
    if sched_cfg and sched_cfg.get("type") == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=_resolve_lr_step(sched_cfg, int(tr_cfg["total_iters"])),
            gamma=float(sched_cfg.get("gamma", 0.5)),
        )

    amp_enabled = device.type == "cuda" and bool(tr_cfg.get("mixed_precision", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    criterion = nn.L1Loss() #L1 pixel loss (also matches SwinIR's training objective)
    metrics = ReferenceMetrics(device=device, use_lpips=False)

    ckpt_dir = Path(cfg["output"]["checkpoints"])

    #load val, log and save info from the config
    total_iters = int(tr_cfg["total_iters"])
    # Intervals scale with total_iters (see _resolve_interval); floors keep short
    # pilots sane. Defaults: log ~200x, validate ~20x, save ~10x over the run.
    log_every  = _resolve_interval(tr_cfg, total_iters, "log",  default_div=200, floor=10)
    val_every  = _resolve_interval(tr_cfg, total_iters, "val",  default_div=20,  floor=50)
    save_every = _resolve_interval(tr_cfg, total_iters, "save", default_div=10,  floor=100)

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

        scaler.scale(loss).backward()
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
            val_metrics = _validate(model, valid_loader, device, scale, metrics, criterion, save_dir=val_save_dir)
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
# Training function for GAN  including discriminator-generator training
# ---------------------------------------------------------------------------

def _train_gan(
    model,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    logger: Logger,
    val_save_dir=None,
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

    # Optional LR decay (opt-in): if no lr_scheduler in config, behaviour is
    # unchanged. Both G and D share the same schedule, stepped once per iter.
    sched_g = sched_d = None
    sched_cfg = tr_cfg.get("lr_scheduler")
    if sched_cfg and sched_cfg.get("type") == "step":
        _step = _resolve_lr_step(sched_cfg, int(tr_cfg["total_iters"]))
        _gamma = float(sched_cfg.get("gamma", 0.5))
        sched_g = torch.optim.lr_scheduler.StepLR(opt_g, step_size=_step, gamma=_gamma)
        sched_d = torch.optim.lr_scheduler.StepLR(opt_d, step_size=_step, gamma=_gamma)

    amp_enabled = device.type == "cuda" and bool(tr_cfg.get("mixed_precision", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    pixel_criterion = nn.L1Loss()
    metrics = ReferenceMetrics(device=device, use_lpips=True)  # track LPIPS for the GAN (perceptual monitoring)
    ckpt_dir = Path(cfg["output"]["checkpoints"])

    total_iters = int(tr_cfg["total_iters"])
    # Default: 70 % pre-training, 30 % adversarial (approximates the paper's 10:1 ratio
    # under a reduced total budget)
    pretrain_iters = int(tr_cfg.get("pretrain_iters", int(total_iters * 0.7)))
    # Intervals scale with total_iters (see _resolve_interval); floors keep short
    # pilots sane. The GAN validates more often (~30x) than the standard loop because
    # its adversarial phase is only part of the run — more points track the LPIPS dip.
    log_every  = _resolve_interval(tr_cfg, total_iters, "log",  default_div=200, floor=10)
    val_every  = _resolve_interval(tr_cfg, total_iters, "val",  default_div=30,  floor=50)
    save_every = _resolve_interval(tr_cfg, total_iters, "save", default_div=10,  floor=100)

    current_iter = 0
    best_psnr    = float("-inf")
    running_g    = running_d = running_pixel = 0.0

    resume = tr_cfg.get("resume")
    if resume:
        ckpt = load_checkpoint(resume, device)
        if "g_state"    in ckpt: model.generator.load_state_dict(ckpt["g_state"])
        if "d_state"    in ckpt: model.discriminator.load_state_dict(ckpt["d_state"])
        if "g_optimizer" in ckpt: opt_g.load_state_dict(ckpt["g_optimizer"])
        if "d_optimizer" in ckpt: opt_d.load_state_dict(ckpt["d_optimizer"])
        if "scaler_state" in ckpt: scaler.load_state_dict(ckpt["scaler_state"])
        if sched_g and ckpt.get("sched_g"): sched_g.load_state_dict(ckpt["sched_g"])
        if sched_d and ckpt.get("sched_d"): sched_d.load_state_dict(ckpt["sched_d"])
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
            "sched_g": sched_g.state_dict() if sched_g else None,
            "sched_d": sched_d.state_dict() if sched_d else None,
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
            if sched_g is not None:
                sched_g.step()

            running_g     += float(g_loss.item())
            running_pixel += float(g_loss.item())  # phase 1: g_loss IS the pixel L1
            current_iter += 1
            pbar.update(1)

            if current_iter % log_every == 0:
                logger.log(current_iter, {
                    "train/pixel_loss": running_pixel / log_every,
                    "train/g_loss": running_g / log_every,
                    "train/g_lr":   opt_g.param_groups[0]["lr"],
                })
                running_g = running_pixel = 0.0

            if current_iter % val_every == 0:
                val_metrics = _validate(model, valid_loader, device, scale, metrics, criterion=pixel_criterion, save_dir=val_save_dir)
                logger.log(current_iter, val_metrics)
                if val_metrics["val/psnr"] > best_psnr:
                    best_psnr = val_metrics["val/psnr"]
                    _save_ckpt(ckpt_dir / "best.pth")
                    print(f"  → new best PSNR {best_psnr:.3f} dB — saved best.pth")

            if current_iter % save_every == 0:
                _save_ckpt(ckpt_dir / "latest.pth")

        print(f"\nPhase 1 complete at iter {current_iter} | best PSNR {best_psnr:.3f} dB")
        # Freeze  end-of-pretraining checkpoint (kept, not overwritten) so you can
        # resume adversarial tuning from here repeatedly without redoing pretraining.
        _save_ckpt(ckpt_dir / "pre.pth")
        print(f"  → saved end-of-pretraining checkpoint: {ckpt_dir / 'pre.pth'}")

    # ------------------------------------------------------------------
    # Phase 2: adversarial training
    # ------------------------------------------------------------------
    pbar.set_description(f"Phase 2 — adversarial fine-tuning ({pretrain_iters}→{total_iters})")
    running_g = running_d = running_pixel = 0.0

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
            l_pixel = pixel_criterion(sr, hr_imgs).detach()  # pixel component, for logging only
        scaler.scale(g_loss).backward()
        scaler.step(opt_g)

        scaler.update()
        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()

        running_g     += float(g_loss.item())
        running_d     += float(d_loss.item())
        running_pixel += float(l_pixel.item())
        current_iter += 1
        pbar.update(1)

        if current_iter % log_every == 0:
            logger.log(current_iter, {
                "train/pixel_loss": running_pixel / log_every,
                "train/g_loss": running_g / log_every,
                "train/d_loss": running_d / log_every,
                "train/g_lr":   opt_g.param_groups[0]["lr"],
            })
            running_g = running_d = running_pixel = 0.0

        if current_iter % val_every == 0:
            val_metrics = _validate(model, valid_loader, device, scale, metrics, criterion=pixel_criterion, save_dir=val_save_dir)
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

    
    plt.rcParams.update({
        "font.family":       "serif",
        "font.serif":        ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset":  "dejavuserif",
        "font.size":         10,
        "axes.titlesize":    11,
        "axes.labelsize":    10,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.8,
        "grid.color":        "#C0C0C0",
        "grid.linewidth":    0.6,
        "axes.axisbelow":    True,
        "legend.frameon":    False,
    })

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

    n_cols = 4 if is_gan else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5))
    fig.suptitle(out_path.parent.name)

    # --- Panel (a): training loss (pixel L1) ---
    ax = axes[0]
    if is_gan:
        ti, tv = _series("train/pixel_loss")
        ax.set_title("(a) Pixel loss (train)")
    else:
        ti, tv = _series("train/loss")
        ax.set_title("(a) Train loss")
    ax.plot(ti, tv, color="tab:blue", alpha=0.7, linewidth=0.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("L1 Loss")
    ax.grid(True, alpha=0.25)

    # --- Panel (b): validation PSNR ---
    ax = axes[1]
    pi, pv = _series("val/psnr")
    if pi:
        ax.plot(pi, pv, color="tab:green", linewidth=2, marker="o", markersize=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(b) Val PSNR")
    ax.grid(True, alpha=0.25)

    # --- Panel (c): GAN validation LPIPS (lower = better) (maybe dont need this?)
    if is_gan:
        ax = axes[2]
        li, lv = _series("val/lpips")
        if li:
            ax.plot(li, lv, color="tab:purple", linewidth=2, marker="o", markersize=3)
        else:
            ax.text(0.5, 0.5, "val/lpips not logged",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("LPIPS")
        ax.set_title("(c) Val LPIPS (lower = better)")
        ax.grid(True, alpha=0.25)

    # --- Panel (d): GAN adversarial G / D loss (phase 2 only) ---
    if is_gan:
        ax = axes[3]
        gi, gv = _series("train/g_loss")
        di, dv = _series("train/d_loss")
        if di:
            adv_start = min(di)
            # Restrict G loss to the adversarial phase so it's on a comparable
            # scale to D (in phase 1, train/g_loss is just the pixel L1).
            g_adv = [(s, v) for s, v in zip(gi, gv) if s >= adv_start]
            if g_adv:
                gs, gvv = zip(*g_adv)
                ax.plot(gs, gvv, label="G loss (total)", color="tab:blue", alpha=0.8, linewidth=0.8)
            ax.plot(di, dv, label="D loss", color="tab:red", alpha=0.8, linewidth=0.8)
            ax.legend(loc="upper right")
        else:
            ax.text(0.5, 0.5, "no adversarial phase\n(pre-training only)",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.set_title("(d) Adversarial G / D loss")
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → loss plot saved to {out_path}")


def _parse_args():
    """Parse command-line arguments for the training entry point.

    Returns:
        Parsed :class:`argparse.Namespace` with ``config``, ``name``,
        ``resume``, ``lr``, ``total_iters``, and ``set`` fields.
    """
    p = argparse.ArgumentParser(description="Train an SR model for AVAI2026")
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--name", default=None,
                   help="Run name — all outputs go to runs/<model>/<name>/")
    p.add_argument("--resume", default=None,
                   help="Path to checkpoint to resume from")
    # Convenience overrides for hyperparameter tuning (avoid editing configs).
    p.add_argument("--lr", type=float, default=None,
                   help="Override learning rate. Sets every LR key present in the "
                        "config (learning_rate, and g/d_learning_rate for the GAN).")
    p.add_argument("--total_iters", type=int, default=None,
                   help="Override training.total_iters (use a short budget for pilots).")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Override any config value by dotted path, e.g. "
                        "--set model.n_iter=8 --set model.loss_weights.adversarial=0.001 "
                        ". Repeatable. The key must already exist in the config.")
    p.add_argument("--save_val_images", action="store_true",
                   help="Save LR|SR|HR strips of the validation images each validation "
                        "(overwritten each time) to <output>/val_samples/. Useful for "
                        "visually monitoring GAN quality during training.")
    return p.parse_args()


#might remove towards the end
def _apply_overrides(cfg: dict, args) -> list:
    """Apply CLI hyperparameter overrides to *cfg* in place.

    --lr and --total_iters are convenience shortcuts; --set KEY=VALUE overrides
    any existing config entry by dotted path (value parsed as YAML, so numbers
    and booleans are typed correctly). Overriding a key that does not already
    exist raises KeyError, so typos cannot silently create a junk setting.

    Returns:
        A list of human-readable "key=value" strings describing what was changed
        (for logging).
    """
    applied = []

    if args.lr is not None:
        tr = cfg["training"]
        lr_keys = [k for k in ("learning_rate", "g_learning_rate", "d_learning_rate") if k in tr]
        if not lr_keys:
            raise KeyError("--lr given but the config has no learning-rate key.")
        for k in lr_keys:
            tr[k] = args.lr
            applied.append(f"training.{k}={args.lr}")

    if args.total_iters is not None:
        cfg["training"]["total_iters"] = args.total_iters
        applied.append(f"training.total_iters={args.total_iters}")

    for item in args.set:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got: {item!r}")
        key, _, raw = item.partition("=")
        value = yaml.safe_load(raw)  # types "1e-4"->float, "8"->int, "true"->bool
        parts = key.split(".")
        d = cfg
        for p in parts[:-1]:
            if not isinstance(d, dict) or p not in d:
                raise KeyError(f"--set key not found in config: {key!r} (at {p!r})")
            d = d[p]
        leaf = parts[-1]
        if not isinstance(d, dict) or leaf not in d:
            raise KeyError(f"--set key not found in config: {key!r} (at {leaf!r})")
        d[leaf] = value
        applied.append(f"{key}={value}")

    return applied


def _init_from_pretrained(model, path: str, device: torch.device) -> None:
    """Warm-start *model* from a pretrained checkpoint with a partial (strict=False) load.

    Handles the official SwinIR/KAIR key (``params``/``params_ema``), this repo's
    ``model_state``, and raw state dicts. Layers whose shapes match are copied;
    the rest (e.g. an extra upsample stage when going x8 -> x16) stay as initialised.
    """
    ckpt = load_checkpoint(path, device)
    if   "params"      in ckpt: state = ckpt["params"]
    elif "params_ema"  in ckpt: state = ckpt["params_ema"]
    elif "model_state" in ckpt: state = ckpt["model_state"]
    else:                       state = ckpt
    result = model.load_state_dict(state, strict=False)
    total  = len(model.state_dict())
    loaded = total - len(result.missing_keys)
    print(f"Warm-start from {path}: loaded {loaded}/{total} tensors "
          f"({len(result.missing_keys)} left random-init, {len(result.unexpected_keys)} unexpected).")
    if result.missing_keys:
        print(f"  random-init tensors: {result.missing_keys}")
    if result.unexpected_keys:
        print(f"  unexpected (ignored): {result.unexpected_keys}")


def main():
    """Entry point: load config, build model and data loaders, run training."""
    args = _parse_args()
    cfg = _load_yaml(args.config)

    # Apply CLI hyperparameter overrides (--lr / --total_iters / --set) before
    # anything else reads the config.
    overrides = _apply_overrides(cfg, args)
    if overrides:
        print("Overrides: " + " | ".join(overrides))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    # Named run: redirect all outputs to runs/<model>/<name>/
    run_dir = None
    if args.name:
        run_dir = ROOT / "runs" / cfg["model"]["name"] / args.name
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg["output"]["checkpoints"] = str(run_dir)
        cfg["output"]["logs"] = str(run_dir)
        print(f"Run directory: {run_dir}")

    # Override resume from CLI if provided
    if args.resume:
        cfg["training"]["resume"] = args.resume

    set_seed(int(cfg["training"].get("seed", 42))) #reproducibility

    log_dir = Path(cfg["output"]["logs"])
    # Opt-in: overwrite LR|SR|HR strips of the val images each validation.
    val_save_dir = (log_dir / "val_samples") if args.save_val_images else None
    is_gan = cfg["model"]["name"] == "gan"
    if is_gan:
        _log_fields = ["train/pixel_loss", "train/g_loss", "train/d_loss", "train/g_lr", "val/loss", "val/psnr", "val/ssim", "val/lpips"]
    else:
        _log_fields = ["train/loss", "val/loss", "val/psnr", "val/ssim"]
    logger = Logger(log_dir, fields=_log_fields)
    print(f"Training started — config: {args.config}")

    model_name = cfg["model"]["name"]

    # Inject scale into model config so from_config() can use it
    if "scale" not in cfg["model"]:
        cfg["model"]["scale"] = cfg["dataset"]["scale"]

    # Save the EFFECTIVE config (after overrides + scale injection) so the run
    # folder documents exactly what was trained.
    if run_dir is not None:
        with open(run_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    model = build_model(model_name, cfg["model"]).to(device)

    # Optional warm-start from a pretrained checkpoint (e.g. finetuning the official
    # SwinIR x8 weights into an x16 model). Partial load: shared layers transfer,
    # scale-specific layers (the extra upsample stage) are left randomly initialised.
    init_from = cfg["model"].get("init_from")
    if init_from and not cfg["training"].get("resume"):
        _init_from_pretrained(model, init_from, device)

    print(f"Model: {model_name} | scale x{cfg['dataset']['scale']}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    train_loader, valid_loader = _build_loaders(cfg)

    #train based on which model we have
    if model_name == "gan":
        _train_gan(model, train_loader, valid_loader, cfg, device, logger, val_save_dir=val_save_dir)
    else:
        _train_standard(model, train_loader, valid_loader, cfg, device, logger, val_save_dir=val_save_dir)

    # Generate loss plot into the run directory
    log_csv = Path(cfg["output"]["logs"]) / "train_log.csv"
    plot_path = Path(cfg["output"]["logs"]) / "loss_plot.png"
    _save_loss_plot(log_csv, plot_path, is_gan=is_gan)


if __name__ == "__main__":
    main()
