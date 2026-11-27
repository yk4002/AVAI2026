#!/usr/bin/env python
# scripts/make_figures_and_tables.py
#
# Generates all figures and the LaTeX results table for the AVAI2026 SR report.
#
# Data sources (all produced by run_experiments.py / evaluate.py / train.py):
#   results/summary.csv                      — mean PSNR/SSIM/LPIPS per (method, condition)
#   results/<method>/<condition>/images/     — saved SR/HR PNG images for qualitative grids
#   logs/<method>_x8/train_log.csv           — training curves
#
# Outputs (written to --out_dir, default: figures/):
#   4_1_comparison.png       Experiment A: bar chart, 3 metrics, all methods
#   4_1_training_curves.png  Experiment A: training loss + val PSNR over iterations
#   4_2_noise.png            Experiment B: metric vs noise level line plots
#   4_3_downscaling.png      Experiment C: grouped x8 vs x16 bar charts
#   qualitative_<cond>.png   Side-by-side SR outputs for selected conditions
#   results_table.tex        LaTeX table of all quantitative results
#
# Usage:
#   python scripts/make_figures_and_tables.py
#   python scripts/make_figures_and_tables.py --results_dir results --log_dir logs --out_dir figures
#
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")  # headless-safe; must come before pyplot import
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

METHODS = ["bicubic", "deep_unfolding", "gan", "transformer"]
METHOD_LABELS = {
    "bicubic":        "Bicubic",
    "deep_unfolding": "Deep Unfolding",
    "gan":            "GAN",
    "transformer":    "Transformer",
}
# Okabe–Ito colourblind-safe palette (one stable colour per method).
COLORS = {
    "bicubic":        "#7F7F7F",  # neutral grey (reference baseline)
    "deep_unfolding": "#0072B2",  # blue
    "gan":            "#D55E00",  # vermillion
    "transformer":    "#009E73",  # green
}

METRICS = ["psnr", "ssim", "lpips"]
METRIC_LABELS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "lpips": "LPIPS ↓"}

# Conditions and their noise sigma (sigma=0 → baseline)
NOISE_CONDITIONS = ["x8", "noise_10", "noise_25", "noise_50"]
NOISE_SIGMAS     = [0, 10, 25, 50]

COND_LABELS = {
    "x8": "Baseline x8",
    "noise_10":    r"Noise $\sigma$=10",
    "noise_25":    r"Noise $\sigma$=25",
    "noise_50":    r"Noise $\sigma$=50",
    "x16":         "x16",
}


# ---------------------------------------------------------------------------
# helpers for graphing
# ---------------------------------------------------------------------------

def _fmt(value: float, metric: str) -> str:
    """Format a metric value for display on a bar or in a table."""
    if metric == "psnr":
        return f"{value:.2f}"
    return f"{value:.4f}"


def _plot_save(fig: plt.Figure, path: Path) -> None:
    """Save a figure as a 300-dpi PNG and a vector PDF, then close it.

    The PDF is the version to embed in a LaTeX report (scales losslessly);
    the PNG is a convenient preview.
    """
    fig.savefig(path, dpi=300, bbox_inches="tight")
    pdf_path = path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path.name}  (+ {pdf_path.name})")


def style() -> None:
    """Apply a clean, publication-ready Matplotlib style to all figures.

    Serif typography (DejaVu Serif is bundled with Matplotlib, so this is
    reproducible on any machine) matches a LaTeX article; de-cluttered spines,
    light grids behind the data, and consistent line/marker weights.
    """
    plt.rcParams.update({
        # --- Typography (serif, to sit well in a LaTeX document) ---
        "font.family":       "serif",
        "font.serif":        ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset":  "dejavuserif",
        "font.size":         10,
        "axes.titlesize":    11,
        "axes.titleweight":  "normal",
        "axes.labelsize":    10,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "legend.fontsize":   8.5,
        "figure.titlesize":  13,
        "figure.titleweight": "bold",
        # --- Figure / export ---
        "figure.dpi":        150,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
        "figure.facecolor":  "white",
        "savefig.facecolor": "white",
        "pdf.fonttype":      42,    # embed TrueType (editable text in the PDF)
        "ps.fonttype":       42,
        # --- Spines & ticks ---
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.8,
        "axes.edgecolor":    "#333333",
        "xtick.direction":   "out",
        "ytick.direction":   "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        # --- Grid (light, behind the data) ---
        "grid.color":        "#C0C0C0",
        "grid.linewidth":    0.6,
        "grid.alpha":        0.4,
        "axes.axisbelow":    True,
        # --- Lines & legend ---
        "lines.linewidth":   1.6,
        "lines.markersize":  4,
        "legend.frameon":    False,
        "legend.handlelength": 1.6,
    })


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_summary(results_dir: Path) -> dict:
    """Load results/summary.csv into a dict keyed by (method, condition).

    Returns:
        { (method, condition): {"psnr": float, "ssim": float, "lpips": float} }
        Only entries with status "OK" and at least one valid metric are included.
    """
    path = results_dir / "summary.csv"
    data: dict = {}
    if not path.exists():
        print(f"  [WARN] summary.csv not found at {path}, plots will be empty.")
        return data

    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "OK":
                continue
            entry: dict = {}
            for m in METRICS:
                raw = row.get(f"mean_{m}", "").strip()
                if raw and raw.lower() != "nan":
                    try:
                        entry[m] = float(raw)
                    except ValueError:
                        pass
            if entry:
                data[(row["method"], row["condition"])] = entry
    return data


def _load_train_log(log_path: Path) -> dict:
    """Read a training log CSV and return separate train / val sequences.

    The Logger (src/utils/log.py) writes train and val metrics into the same
    CSV with first row's keys as column headers. Val rows (val/psnr,
    val/ssim) end up in the train columns. We recover them by value range:
    PSNR for SR is always > 10 dB, while L1 loss is always < 1.0.

    Returns a dict with keys:
        train_steps, train_loss              —  all models
        d_loss                               — GAN discriminator (may be absent)
        val_steps, val_psnr, val_ssim        — recovered val rows
        is_gan                               — boolean value
    Returns an empty dict if the file does not exist or is empty.
    """
    if not log_path.exists():
        return {}

    rows: list[dict] = []
    fieldnames: list[str] = []
    with open(log_path, newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return {}
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    if not rows:
        return {}

    is_gan = "train/g_loss" in fieldnames
    loss_col = "train/g_loss" if is_gan else "train/loss"

    if loss_col not in fieldnames and "val/psnr" not in fieldnames:
        return {}

    # Fixed-column logs (new Logger) have a dedicated val/psnr column; blank = train row
    has_dedicated_val_col = "val/psnr" in fieldnames

    train_steps: list[int] = []
    train_loss:  list[float] = []
    d_loss:      list[float] = []
    val_steps:   list[int] = []
    val_loss:    list[float] = []
    val_psnr:    list[float] = []
    val_ssim:    list[float] = []

    for row in rows:
        try:
            step = int(row["step"])
        except (ValueError, KeyError):
            continue

        if has_dedicated_val_col:
            psnr_raw = row.get("val/psnr", "").strip()
            if psnr_raw:
                try:
                    val_steps.append(step)
                    val_psnr.append(float(psnr_raw))
                    ssim_raw = row.get("val/ssim", "").strip()
                    if ssim_raw:
                        val_ssim.append(float(ssim_raw))
                    vloss_raw = row.get("val/loss", "").strip()
                    if vloss_raw:
                        val_loss.append(float(vloss_raw))
                except ValueError:
                    pass
            else:
                try:
                    loss_raw = row.get(loss_col, "").strip()
                    if not loss_raw:
                        continue
                    train_steps.append(step)
                    train_loss.append(float(loss_raw))
                    if is_gan:
                        d_raw = row.get("train/d_loss", "").strip()
                        d_loss.append(float(d_raw) if d_raw else float("nan"))
                except ValueError:
                    pass
        else:
            # Legacy format: val rows written into train columns;
            # PSNR (>5 dB) distinguishes them from L1 loss (<1.0).
            secondary_col = "train/d_loss" if is_gan else "train/lr"
            try:
                v1 = float(row[loss_col])
            except (ValueError, KeyError):
                continue
            if v1 > 5:
                val_steps.append(step)
                val_psnr.append(v1)
                try:
                    val_ssim.append(float(row.get(secondary_col, "")))
                except (ValueError, TypeError):
                    pass
            else:
                train_steps.append(step)
                train_loss.append(v1)
                if is_gan:
                    try:
                        d_loss.append(float(row.get(secondary_col, "")))
                    except (ValueError, TypeError):
                        d_loss.append(float("nan"))

    result: dict = {
        "train_steps": train_steps,
        "train_loss":  train_loss,
        "val_steps":   val_steps,
        "val_loss":    val_loss,
        "val_psnr":    val_psnr,
        "val_ssim":    val_ssim,
        "is_gan":      is_gan,
    }
    if is_gan:
        result["d_loss"] = d_loss
    return result




# ---------------------------------------------------------------------------
# Figure: 4.1 — Method comparison bar charts (Experiment A)
# ---------------------------------------------------------------------------

def plot_4_1_comparison(summary: dict, methods: list, out_dir: Path) -> None:
    """Bar chart of PSNR / SSIM / LPIPS at x8 for all three methods.

    Args:
        summary:  Loaded via load_summary().
        methods:  Ordered list of method names to include.
        out_dir:  Directory to write 4_1_comparison.png.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    fig.suptitle("Experiment A — Method Comparison (DIV2K x8, bicubic LR)", fontweight="bold")

    for ax, metric in zip(axes, METRICS):
        labels, values, colors = [], [], []
        for m in methods:
            d = summary.get((m, "x8"), {})
            if metric in d:
                labels.append(METHOD_LABELS[m])
                values.append(d[metric])
                colors.append(COLORS[m])

        if not values:
            ax.set_title(f"{METRIC_LABELS[metric]}\n(no data)")
            continue

        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=colors, width=0.55, edgecolor="white", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric])
        ax.yaxis.grid(True, alpha=0.3, linewidth=0.6)
        ax.set_axisbelow(True)

        # Set y-axis range with a small margin below the min value for readability
        if len(values) > 1:
            lo, hi = min(values), max(values)
            margin = (hi - lo) * 0.4 if hi != lo else hi * 0.02
            ax.set_ylim(lo - margin, hi + margin * 1.5)

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.01,
                _fmt(val, metric),
                ha="center", va="bottom", fontsize=8,
            )

    plt.tight_layout()
    _plot_save(fig, out_dir / "4_1_comparison.png")





# ---------------------------------------------------------------------------
# Figure: 4.1 — Training curves (loss + val PSNR)
# ---------------------------------------------------------------------------

def plot_4_1_training_curves(log_dir: Path, methods: list, out_dir: Path) -> None:
    """Two panels: training loss and validation PSNR convergence.

    The 25-image validation set exists only for checkpoint selection (best.pth
    by val PSNR), so we plot val PSNR but not val loss — a train-vs-val loss
    gap would over-interpret such a small sample.

    For GAN a separate figure shows generator and discriminator loss.

    Args:
        log_dir: Root logs directory (expects logs/<method>_x8/train_log.csv).
        methods: Ordered list of method names.
        out_dir: Directory to write 4_1_training_curves.png and 4_1_gan_losses.png.
    """
    logs: dict = {}
    for m in methods:
        d = _load_train_log(log_dir / f"{m}_x8" / "train_log.csv")
        if d and d["train_steps"]:
            logs[m] = d

    if not logs:
        print("  [SKIP] 4_1_training_curves — no training logs found.")
        return

    has_val_psnr = any(len(d["val_steps"]) > 1 for d in logs.values())
    n_cols = 1 + int(has_val_psnr)

    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]
    fig.suptitle("Training Curves (x8)", fontweight="bold")

    # --- (a) Training loss ---
    ax_loss = axes[0]
    for m, d in logs.items():
        if d["train_steps"]:
            ax_loss.plot(d["train_steps"], d["train_loss"],
                         label=METHOD_LABELS[m],
                         color=COLORS[m], linewidth=1.2, alpha=0.9)
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("L1 Loss")
    ax_loss.set_title("(a) Training Loss")
    ax_loss.legend(fontsize=8)
    ax_loss.grid(True, alpha=0.25)
    ax_loss.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    # --- (b) Validation PSNR convergence ---
    if has_val_psnr:
        ax_psnr = axes[1]
        for m, d in logs.items():
            if len(d["val_steps"]) > 1:
                ax_psnr.plot(d["val_steps"], d["val_psnr"],
                             "o-", label=METHOD_LABELS[m], color=COLORS[m],
                             linewidth=1.5, markersize=4)
        ax_psnr.set_xlabel("Iteration")
        ax_psnr.set_ylabel("PSNR (dB)")
        ax_psnr.set_title("(b) Validation PSNR")
        ax_psnr.legend()
        ax_psnr.grid(True, alpha=0.25)

    plt.tight_layout()
    _plot_save(fig, out_dir / "4_1_training_curves.png")

    # --- Separate GAN figure: G loss and D loss ---
    gan_logs = {m: d for m, d in logs.items() if d["is_gan"]}
    if not gan_logs:
        return

    fig2, (ax_g, ax_d) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig2.suptitle("GAN Training Losses (x8)", fontweight="bold")

    for m, d in gan_logs.items():
        if d["train_steps"]:
            ax_g.plot(d["train_steps"], d["train_loss"],
                      label=METHOD_LABELS[m],
                      color=COLORS[m], linewidth=1.2, alpha=0.9)
        if d.get("d_loss"):
            valid = [(s, v) for s, v in zip(d["train_steps"], d["d_loss"])
                     if not np.isnan(v)]
            if valid:
                ss, vs = zip(*valid)
                ax_d.plot(ss, vs, label=METHOD_LABELS[m],
                          color=COLORS[m], linewidth=1.2, alpha=0.9)

    ax_g.set_xlabel("Iteration")
    ax_g.set_ylabel("Loss")
    ax_g.set_title("(a) Generator Loss")
    ax_g.legend(fontsize=8)
    ax_g.grid(True, alpha=0.25)

    ax_d.set_xlabel("Iteration")
    ax_d.set_ylabel("Discriminator Loss")
    ax_d.set_title("(b) Discriminator Loss")
    ax_d.legend()
    ax_d.grid(True, alpha=0.25)

    plt.tight_layout()
    _plot_save(fig2, out_dir / "4_1_gan_losses.png")





# ---------------------------------------------------------------------------
# Figure: 4.2 — Noise degradation line plots (Experiment B)
# ---------------------------------------------------------------------------

def plot_4_2_noise(summary: dict, methods: list, out_dir: Path) -> None:
    """Line plots of PSNR / SSIM / LPIPS vs noise level sigma for all methods.

    The sigma=0 point uses the x8 results.

    Args:
        summary:  Loaded via load_summary().
        methods:  Ordered list of method names.
        out_dir:  Directory to write 4_2_noise.png.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Experiment B — Impact of Noise Degradation", fontweight="bold")

    cond_sigma = dict(zip(NOISE_CONDITIONS, NOISE_SIGMAS))

    for ax, metric in zip(axes, METRICS):
        plotted_any = False
        for m in methods:
            xs, ys = [], []
            for cond, sigma in cond_sigma.items():
                d = summary.get((m, cond), {})
                if metric in d:
                    xs.append(sigma)
                    ys.append(d[metric])
            if len(xs) >= 2:
                ax.plot(xs, ys, "o-", label=METHOD_LABELS[m],
                        color=COLORS[m], linewidth=1.8, markersize=5, zorder=3)
                plotted_any = True

        ax.set_xlabel(r"Noise level $\sigma$ (on [0, 255] scale)")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(NOISE_SIGMAS)
        ax.grid(True, alpha=0.25)
        if plotted_any:
            ax.legend()

    plt.tight_layout()
    _plot_save(fig, out_dir / "4_2_noise.png")


# ---------------------------------------------------------------------------
# Figure: 4.3 — Downscaling comparison (Experiment C)
# ---------------------------------------------------------------------------

def plot_4_3_downscaling(summary: dict, methods: list, out_dir: Path) -> None:
    """Grouped bar charts comparing x8 vs x16 performance for each method.

    Args:
        summary:  Loaded via load_summary().
        methods:  Ordered list of method names.
        out_dir:  Directory to write 4_3_downscaling.png.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Experiment C — Impact of Further Downscaling (x8 vs x16)", fontweight="bold")

    x8_color  = "#4C72B0"  # muted blue
    x16_color = "#DD8452"  # muted orange

    for ax, metric in zip(axes, METRICS):
        x8_vals  = [summary.get((m, "x8"), {}).get(metric, float("nan")) for m in methods]
        x16_vals = [summary.get((m, "x16"),         {}).get(metric, float("nan")) for m in methods]

        # Only plot methods that have at least one valid value
        valid = [i for i, (a, b) in enumerate(zip(x8_vals, x16_vals))
                 if not (np.isnan(a) and np.isnan(b))]
        if not valid:
            ax.set_title(f"{METRIC_LABELS[metric]}\n(no data)")
            continue

        idx    = np.array(valid)
        labels = [METHOD_LABELS[methods[i]] for i in valid]
        v8     = [x8_vals[i]  for i in valid]
        v16    = [x16_vals[i] for i in valid]

        x     = np.arange(len(idx))
        width = 0.38
        bars8  = ax.bar(x - width / 2, v8,  width, label="x8",  color=x8_color,
                        alpha=0.9, edgecolor="white", linewidth=0.8)
        bars16 = ax.bar(x + width / 2, v16, width, label="x16", color=x16_color,
                        alpha=0.9, edgecolor="white", linewidth=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric])
        ax.legend()
        ax.yaxis.grid(True, alpha=0.3, linewidth=0.6)
        ax.set_axisbelow(True)

        # Value labels
        all_finite = [v for v in v8 + v16 if not np.isnan(v)]
        if all_finite:
            lo, hi = min(all_finite), max(all_finite)
            margin = (hi - lo) * 0.35 if hi != lo else hi * 0.02
            ax.set_ylim(lo - margin, hi + margin * 1.5)
        offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.01
        for bar, val in zip(list(bars8) + list(bars16), v8 + v16):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + offset,
                        _fmt(val, metric), ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    _plot_save(fig, out_dir / "4_3_downscaling.png")




# ---------------------------------------------------------------------------
# Figure: Qualitative side-by-side grids
# ---------------------------------------------------------------------------

def plot_qualitative(
    results_dir: Path,
    methods: list,
    conditions: list,
    out_dir: Path,
    image_index: int = 0,
) -> None:
    """Assemble saved LR|SR|HR strips into side-by-side comparison grids.

    evaluate.py saves strips at:
        results/<method>/<condition>/images/{idx:04d}_{method}_{condition}.png

    One figure is produced per condition: one row per method, columns = LR | SR | HR.

    Args:
        results_dir:  Root results directory.
        methods:      Ordered list of method names.
        conditions:   Conditions for which to generate qualitative grids.
        out_dir:      Directory to write qualitative_<condition>.png files.
        image_index:  Which validation image index to show (default 0).
    """
    try:
        from PIL import Image
    except ImportError:
        print("  [SKIP] qualitative figures — Pillow not installed.")
        return

    for cond in conditions:
        panels: list[tuple[str, "Image.Image", "Image.Image", "Image.Image"]] = []

        for m in methods:
            img_dir = results_dir / m / cond / "images"
            if not img_dir.exists():
                continue
            strip_path = img_dir / f"{image_index:04d}_{m}_{cond}.png"
            # Fallback to first available strip if requested index not saved
            if not strip_path.exists():
                strips = sorted(img_dir.glob(f"*_{m}_{cond}.png"))
                if not strips:
                    continue
                strip_path = strips[0]
            img = Image.open(strip_path).convert("RGB")
            w, h = img.size
            pw = w // 3
            lr_panel = img.crop((0,      0, pw,     h))
            sr_panel = img.crop((pw,     0, pw * 2, h))
            hr_panel = img.crop((pw * 2, 0, w,      h))
            panels.append((METHOD_LABELS[m], lr_panel, sr_panel, hr_panel))

        if not panels:
            continue

        # Layout: one row per method, columns = LR | SR | HR
        n_rows = len(panels)
        fig, axes = plt.subplots(n_rows, 3, figsize=(10, 3.2 * n_rows),
                                 squeeze=False)
        fig.suptitle(
            f"Qualitative Results — {COND_LABELS.get(cond, cond)}",
            fontweight="bold", fontsize=11,
        )

        col_titles = ["LR (bicubic up)", "SR (model)", "HR (ground truth)"]
        for col, title in enumerate(col_titles):
            axes[0][col].set_title(title, fontsize=9, pad=4)

        for row, (label, lr_p, sr_p, hr_p) in enumerate(panels):
            for col, panel in enumerate([lr_p, sr_p, hr_p]):
                ax = axes[row][col]
                ax.imshow(np.array(panel))
                # Keep a thin frame around each panel but no ticks. (axis("off")
                # would also hide the row labels below, so set ticks off instead.)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#CCCCCC")
                    spine.set_linewidth(0.6)
            # Method name as a vertical label to the left of the first column.
            axes[row][0].text(
                -0.06, 0.5, label, transform=axes[row][0].transAxes,
                rotation=90, ha="center", va="center",
                fontsize=9, fontweight="bold",
            )

        plt.tight_layout()
        _plot_save(fig, out_dir / f"qualitative_{cond}.png")


# ---------------------------------------------------------------------------
# LaTeX table
# ---------------------------------------------------------------------------

def write_latex_table(summary: dict, methods: list, out_dir: Path) -> None:
    """Write a LaTeX longtable of all quantitative results.

    Rows are ordered by condition then method. The best value per metric per
    condition is bold. Conditions with no data are omitted.

    Args:
        summary: Loaded via load_summary().
        methods: Ordered list of method names.
        out_dir: Directory to write results_table.tex.
    """
    all_conditions = ["x8", "noise_10", "noise_25", "noise_50", "x16"]

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Quantitative results on the DIV2K validation set (100 images). "
        r"PSNR and SSIM: higher is better ($\uparrow$). "
        r"LPIPS: lower is better ($\downarrow$). "
        r"Best result per condition \textbf{bold}.}",
        r"\label{tab:results}",
        r"\begin{tabular}{llrrr}",
        r"\hline",
        r"Condition & Method & PSNR (dB) $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\",
        r"\hline",
    ]

    for cond in all_conditions:
        # Collect all values for this condition to identify best per metric
        cond_data = {m: summary.get((m, cond), {}) for m in methods}
        if not any(cond_data.values()):
            continue

        best: dict = {}
        for metric in METRICS:
            vals = {m: cond_data[m][metric] for m in methods if metric in cond_data[m]}
            if vals:
                best[metric] = min(vals, key=vals.get) if metric == "lpips" else max(vals, key=vals.get)

        first = True
        for m in methods:
            d = cond_data[m]
            if not d:
                continue
            cond_str = COND_LABELS.get(cond, cond).replace("$", r"\$") if first else ""
            first = False

            def _cell(metric: str) -> str:
                if metric not in d:
                    return "--"
                val = _fmt(d[metric], metric)
                return r"\textbf{" + val + "}" if best.get(metric) == m else val

            lines.append(
                f"{cond_str} & {METHOD_LABELS[m]} & "
                f"{_cell('psnr')} & {_cell('ssim')} & {_cell('lpips')} \\\\"
            )
        lines.append(r"\hline")

    lines += [r"\end{tabular}", r"\end{table}"]

    path = out_dir / "results_table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate all report figures and the LaTeX results table."
    )
    p.add_argument("--results_dir", default="results",
                   help="Root directory written by run_experiments.py (default: results/)")
    p.add_argument("--log_dir",     default="logs",
                   help="Root training-log directory (default: logs/)")
    p.add_argument("--out_dir",     default="figures",
                   help="Output directory for all figures (default: figures/)")
    p.add_argument("--methods", nargs="+", default=METHODS,
                   choices=METHODS, help="Methods to include (default: all four)")
    p.add_argument("--skip_qualitative", action="store_true",
                   help="Skip qualitative grids (useful if no images saved yet)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    results_dir = ROOT / args.results_dir
    log_dir     = ROOT / args.log_dir
    out_dir     = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    style()

    methods = args.methods
    print(f"Results dir : {results_dir}")
    print(f"Log dir     : {log_dir}")
    print(f"Output dir  : {out_dir}")
    print(f"Methods     : {methods}\n")

    summary = load_summary(results_dir)
    if summary:
        print(f"Loaded {len(summary)} (method, condition) result entries from summary.csv")
    else:
        print("  [WARN] No results loaded,  quantitative plots will be blank.")

    # --- Experiment A ---
    print("\n[4.1] Method comparison bar charts")
    plot_4_1_comparison(summary, methods, out_dir)

    print("[4.1] Training curves")
    plot_4_1_training_curves(log_dir, methods, out_dir)

    # --- Experiment B ---
    print("\n[4.2] Noise degradation line plots")
    plot_4_2_noise(summary, methods, out_dir)

    # --- Experiment C ---
    print("\n[4.3] Downscaling comparison")
    plot_4_3_downscaling(summary, methods, out_dir)

    # --- Qualitative ---
    if not args.skip_qualitative:
        print("\n[Qualitative] Side-by-side comparison grids")
        all_conditions = ["x8", "noise_10", "noise_25", "noise_50", "x16"]
        plot_qualitative(results_dir, methods, all_conditions, out_dir)

    # --- LaTeX table ---
    print("\n[Table] LaTeX results table")
    write_latex_table(summary, methods, out_dir)

    print(f"\nDone. All outputs in {out_dir}/")


if __name__ == "__main__":
    main()
