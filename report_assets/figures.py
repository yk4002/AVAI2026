"""Publication-style figures for the SR report."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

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


def _save_figure(
    fig: plt.Figure,
    name: str,
    output_dir: Path = FIGURES_DIR,
    dpi: int = PNG_PREVIEW_DPI,
) -> None:
    """Save a PNG figure at the requested resolution."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.set_facecolor("white")
    fig.savefig(
        output_dir / f"{name}.png",
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=SAVE_PAD_IN,
        facecolor="white",
    )
    plt.close(fig)
    LOGGER.info("Wrote %s.png", name)


def _native_resolution_dpi(fig: plt.Figure) -> int:
    """Choose a DPI that keeps every displayed image at its source resolution."""
    fig.set_dpi(PNG_PREVIEW_DPI)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    required_scale = 1.0
    for axis in fig.axes:
        for image in axis.get_images():
            height, width = image.get_array().shape[:2]
            bounds = image.get_window_extent(renderer)
            if bounds.width <= 0 or bounds.height <= 0:
                raise RuntimeError("Qualitative image has an empty display area")
            required_scale = max(
                required_scale,
                width / bounds.width,
                height / bounds.height,
            )
    return max(
        PNG_PREVIEW_DPI,
        math.ceil(PNG_PREVIEW_DPI * required_scale) + 1,
    )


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


def _qual_row(
    case: QualImage,
    condition: str,
    hr_label: str,
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
) -> list[tuple[str, str | None, np.ndarray]]:
    """Load HR and model outputs, attaching metrics to SR panels."""
    hr = images.load_hr(case.image_id)
    panels = [(hr_label, None, hr)]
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
    """Draw three panels above two centered panels for each comparison."""
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, FIGURE_HEIGHTS_IN[name]))
    grid = fig.add_gridspec(len(rows), 1)
    panel_slots = (
        (0, 0, 2),
        (0, 2, 4),
        (0, 4, 6),
        (1, 1, 3),
        (1, 3, 5),
    )
    for row_index, (case, condition, hr_label) in enumerate(rows):
        noise_figure = name == "qual_noise"
        comparison_grid = grid[row_index].subgridspec(
            2,
            6,
            wspace=FIGURE_LAYOUT[
                "qual_noise_wspace" if noise_figure else "qual_wspace"
            ],
            hspace=FIGURE_LAYOUT["qual_tier_hspace"],
        )
        panels = _qual_row(case, condition, hr_label, runs, images)
        for panel_index, (label, detail, image) in enumerate(panels):
            grid_row, start_col, end_col = panel_slots[panel_index]
            axis = fig.add_subplot(
                comparison_grid[grid_row, start_col:end_col]
            )
            _draw_image(axis, image)
            axis.text(
                0.5,
                -0.03,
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
                    -0.13,
                    detail,
                    transform=axis.transAxes,
                    ha="center",
                    va="top",
                    fontsize=FIGURE_LAYOUT["qual_metric_fontsize"],
                    clip_on=False,
                )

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
    _save_figure(fig, name, output_dir, dpi=_native_resolution_dpi(fig))


def make_qual_x8(
    cases: Sequence[QualImage],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw full-image x8 comparisons for the selected test image."""
    rows = [(case, "x8", "HR") for case in cases]
    _make_qual_figure("qual_x8", rows, runs, images, output_dir)


def make_qual_x16(
    cases: Sequence[QualImage],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw full-image x16 comparisons for the selected test image."""
    rows = [(case, "x16", "HR") for case in cases]
    _make_qual_figure("qual_x16", rows, runs, images, output_dir)


def make_qual_noise(
    case: QualImage,
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw the selected image at all noise levels."""
    rows = [
        (case, condition, f"HR (σ={condition.split('_', 1)[1]})")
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

