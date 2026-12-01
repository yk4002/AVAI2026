"""Publication-style figures for the SR report."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import cv2

from report_assets.config import (
    CONDITIONS,
    FIGURES_DIR,
    FIGURE_HEIGHTS_IN,
    FIGURE_LAYOUT,
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_LINESTYLES,
    METHOD_MARKERS,
    METHODS,
    METRICS,
    NOISE_CONDITIONS,
    NOISE_SIGMAS,
    PANEL_LABELS,
    PNG_PREVIEW_DPI,
    SAVE_PAD_IN,
    TEXT_WIDTH_IN,
)
from report_assets.data import ImageStore, QualImage
from report_assets.metrics import RunMetrics

LOGGER = logging.getLogger(__name__)


def _save_figure(fig: plt.Figure, name: str, output_dir: Path = FIGURES_DIR) -> None:
    """Save a 200-dpi PNG figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.set_facecolor("white")
    fig.savefig(
        output_dir / f"{name}.png",
        format="png",
        dpi=PNG_PREVIEW_DPI,
        bbox_inches="tight",
        pad_inches=SAVE_PAD_IN,
        facecolor="white",
    )
    plt.close(fig)
    LOGGER.info("Wrote %s.png", name)


def _panel_label(ax: plt.Axes, label: str) -> None:
    """Place a bold panel marker just above the plotting area."""
    ax.text(
        0.0,
        1.04,
        label,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=FIGURE_LAYOUT["panel_label_fontsize"],
        va="bottom",
    )


def _draw_image(ax: plt.Axes, image_rgb: np.ndarray) -> None:
    """Display a full RGB image without axes, ticks, or interpolated pixels."""
    ax.imshow(np.clip(image_rgb, 0, 255).astype(np.uint8), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def _nearest_upsample_lr(lr_rgb: np.ndarray, hr_shape: tuple[int, ...]) -> np.ndarray:
    """Upsample LR for side-by-side display at the HR panel dimensions."""
    height, width = hr_shape[:2]
    return cv2.resize(lr_rgb, (width, height), interpolation=cv2.INTER_NEAREST)


def _qual_row(
    case: QualImage,
    condition: str,
    lr_label: str,
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
) -> list[tuple[str, str | None, np.ndarray]]:
    """Load six full-image panels and attach metrics to SR outputs only."""
    hr = images.load_hr(case.image_id)
    lr = _nearest_upsample_lr(images.load_lr(case.image_id, condition), hr.shape)
    panels = [
        ("HR", None, hr),
        (lr_label, None, lr),
    ]
    for method in METHODS:
        sr = images.load_sr(method, condition, case.image_index)
        metrics = runs[(method, condition)].per_image[case.image_index]
        panels.append(
            (
                METHOD_LABELS[method],
                f"{metrics['psnr']:.2f} dB / {metrics['lpips']:.4f}",
                sr,
            )
        )
    return panels


def _make_qual_figure(
    name: str,
    rows: Sequence[tuple[QualImage, str, str]],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path,
) -> None:
    """Draw each comparison as a two-row, three-column panel grid."""
    fig, axes = plt.subplots(
        len(rows) * 2,
        3,
        figsize=(TEXT_WIDTH_IN, FIGURE_HEIGHTS_IN[name]),
        squeeze=False,
    )
    for row_index, (case, condition, lr_label) in enumerate(rows):
        panels = _qual_row(case, condition, lr_label, runs, images)
        for panel_index, (label, detail, image) in enumerate(panels):
            axis = axes[
                row_index * 2 + panel_index // 3,
                panel_index % 3,
            ]
            _draw_image(axis, image)
            axis.text(
                0.5,
                -0.045,
                label,
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=FIGURE_LAYOUT["qual_header_fontsize"],
                fontweight="bold",
                clip_on=False,
            )
            if detail:
                axis.text(
                    0.5,
                    -0.18,
                    detail,
                    transform=axis.transAxes,
                    ha="center",
                    va="top",
                    fontsize=FIGURE_LAYOUT["qual_metric_fontsize"],
                    clip_on=False,
                )

    noise_figure = name == "qual_noise"
    fig.subplots_adjust(
        left=0.025,
        right=0.99,
        top=0.97,
        bottom=0.08,
        wspace=FIGURE_LAYOUT[
            "qual_noise_wspace" if noise_figure else "qual_wspace"
        ],
        hspace=FIGURE_LAYOUT[
            "qual_noise_hspace" if noise_figure else "qual_hspace"
        ],
    )
    _save_figure(fig, name, output_dir)


def make_qual_x8(
    cases: Sequence[QualImage],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw full-image x8 comparisons for the selected test image."""
    rows = [(case, "x8", "LR (x8)") for case in cases]
    _make_qual_figure("qual_x8", rows, runs, images, output_dir)


def make_qual_x16(
    cases: Sequence[QualImage],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw full-image x16 comparisons for the selected test image."""
    rows = [(case, "x16", "LR (x16)") for case in cases]
    _make_qual_figure("qual_x16", rows, runs, images, output_dir)


def make_qual_noise(
    case: QualImage,
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw the selected image at all noise levels."""
    rows = [
        (case, condition, f"Noisy LR (σ={condition.split('_', 1)[1]})")
        for condition in NOISE_CONDITIONS
    ]
    _make_qual_figure("qual_noise", rows, runs, images, output_dir)


def make_noise_curves(
    runs: Mapping[tuple[str, str], RunMetrics],
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot all four methods across clean x8 and three noise levels."""
    conditions = ("x8", *NOISE_CONDITIONS)
    fig, axes = plt.subplots(
        1,
        len(METRICS),
        figsize=(TEXT_WIDTH_IN, FIGURE_HEIGHTS_IN["noise_curves"]),
        squeeze=False,
    )
    x_values = np.asarray(NOISE_SIGMAS)
    for panel_index, (axis, metric, ylabel) in enumerate(
        zip(axes[0], METRICS, METRIC_AXIS_LABELS)
    ):
        for method in METHODS:
            y_values = [
                runs[(method, condition)].summary(metric).mean
                for condition in conditions
            ]
            axis.plot(
                x_values,
                y_values,
                color=METHOD_COLORS[method],
                marker=METHOD_MARKERS[method],
                linestyle=METHOD_LINESTYLES[method],
                label=METHOD_LABELS[method],
            )
        axis.set_xlabel(r"Noise level $\sigma$")
        axis.set_ylabel(ylabel)
        axis.set_xticks(x_values)
        axis.grid(axis="y", alpha=FIGURE_LAYOUT["grid_alpha"])
        _panel_label(axis, PANEL_LABELS[panel_index])

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, FIGURE_LAYOUT["noise_legend_y"]),
        ncol=len(METHODS),
        handlelength=1.4,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.22, top=0.78, wspace=0.42)
    _save_figure(fig, "noise_curves", output_dir)


def make_perception_distortion(
    runs: Mapping[tuple[str, str], RunMetrics],
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot one mean-PSNR/LPIPS point per method for the clean x8 setting."""
    fig, axis = plt.subplots(
        figsize=(TEXT_WIDTH_IN, FIGURE_HEIGHTS_IN["perception_distortion"])
    )
    for method in METHODS:
        run = runs[(method, "x8")]
        axis.scatter(
            run.summary("psnr").mean,
            run.summary("lpips").mean,
            marker=METHOD_MARKERS[method],
            s=26,
            linewidth=0.7,
            color=METHOD_COLORS[method],
            zorder=2,
        )

    method_handles = [
        Line2D(
            [],
            [],
            marker=METHOD_MARKERS[method],
            linestyle="none",
            markerfacecolor=METHOD_COLORS[method],
            markeredgecolor=METHOD_COLORS[method],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
        for method in METHODS
    ]
    fig.legend(
        handles=method_handles,
        title="Method",
        loc="upper center",
        bbox_to_anchor=(0.5, FIGURE_LAYOUT["distortion_method_legend_y"]),
        ncol=len(method_handles),
        handletextpad=0.35,
        columnspacing=0.8,
    )
    axis.set_xlabel("Mean PSNR (dB)")
    axis.set_ylabel(r"Mean LPIPS ($\times8$; lower is better)")
    axis.grid(axis="y", alpha=FIGURE_LAYOUT["grid_alpha"])
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.17, top=0.82)
    _save_figure(fig, "perception_distortion", output_dir)


METRIC_AXIS_LABELS = ("PSNR (dB)", "SSIM", "LPIPS")

