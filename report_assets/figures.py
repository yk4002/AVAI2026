"""Publication-style figures for the SR report."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import cv2

from report_assets.config import (
    CONDITION_LABELS,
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


def _draw_node(
    ax: plt.Axes,
    position: tuple[float, float, float, float],
    label: str,
    facecolor: str,
    edgecolor: str = "#555555",
    fontsize: float | None = None,
) -> None:
    """Draw a rounded diagram node and centered label."""
    x, y, width, height = position
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=FIGURE_LAYOUT["pipeline_linewidth"],
        edgecolor=edgecolor,
        facecolor=facecolor,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height / 2,
        label,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize or FIGURE_LAYOUT["pipeline_fontsize"],
        color="#202020",
        linespacing=1.15,
    )


def _arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#555555",
    linestyle: str = "-",
    connectionstyle: str = "arc3",
) -> None:
    """Draw a light-weight arrow in axes coordinates."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=FIGURE_LAYOUT["pipeline_linewidth"],
            color=color,
            linestyle=linestyle,
            connectionstyle=connectionstyle,
            transform=ax.transAxes,
            clip_on=False,
        )
    )


def make_pipeline(output_dir: Path = FIGURES_DIR) -> None:
    """Draw the degradation, model, and metric flow."""
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, FIGURE_HEIGHTS_IN["pipeline"]))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    hr = (0.025, 0.60, 0.12, 0.20)
    lr8 = (0.19, 0.60, 0.15, 0.20)
    condition_nodes = {
        "clean": (0.41, 0.75, 0.20, 0.14),
        "noise": (0.41, 0.48, 0.20, 0.16),
        "x16": (0.41, 0.20, 0.20, 0.15),
    }
    method_nodes = {
        method: (0.68, y, 0.16, 0.12)
        for method, y in zip(METHODS, (0.78, 0.59, 0.40, 0.21))
    }
    sr = (0.88, 0.60, 0.08, 0.20)
    metrics = (0.39, 0.025, 0.48, 0.14)

    _draw_node(ax, hr, "HR\nreference", "#F2F2F2")
    _draw_node(ax, lr8, "Provided\nbicubic ×8 LR", "#E6E6E6")
    _draw_node(ax, condition_nodes["clean"], "Clean ×8", "#F5F5F5")
    _draw_node(
        ax,
        condition_nodes["noise"],
        "Gaussian noise\nσ = 10, 25, 50",
        "#F5F5F5",
    )
    _draw_node(ax, condition_nodes["x16"], "Bicubic ↓2 → ×16", "#F5F5F5")
    for method, position in method_nodes.items():
        _draw_node(
            ax,
            position,
            METHOD_LABELS[method],
            "#FFFFFF",
            edgecolor=METHOD_COLORS[method],
        )
    _draw_node(ax, sr, "SR", "#E6E6E6")
    _draw_node(ax, metrics, "PSNR  ·  SSIM  ·  LPIPS     (SR vs HR)", "#F2F2F2")

    _arrow(ax, (hr[0] + hr[2], hr[1] + hr[3] / 2), (lr8[0], lr8[1] + lr8[3] / 2))
    branch_x = 0.37
    _arrow(ax, (lr8[0] + lr8[2], lr8[1] + lr8[3] / 2), (branch_x, 0.82))
    _arrow(ax, (lr8[0] + lr8[2], lr8[1] + lr8[3] / 2), (branch_x, 0.56))
    _arrow(ax, (lr8[0] + lr8[2], lr8[1] + lr8[3] / 2), (branch_x, 0.275))

    condition_bus_x = 0.64
    for position in condition_nodes.values():
        center_y = position[1] + position[3] / 2
        ax.plot(
            (position[0] + position[2], condition_bus_x),
            (center_y, center_y),
            color="#888888",
            linewidth=FIGURE_LAYOUT["pipeline_linewidth"],
            transform=ax.transAxes,
        )
    ax.plot((condition_bus_x, condition_bus_x), (0.27, 0.82),
            color="#888888", linewidth=FIGURE_LAYOUT["pipeline_linewidth"],
            transform=ax.transAxes)
    for position in method_nodes.values():
        center_y = position[1] + position[3] / 2
        _arrow(ax, (condition_bus_x, center_y), (position[0], center_y))

    model_bus_x = 0.86
    for position in method_nodes.values():
        center_y = position[1] + position[3] / 2
        ax.plot(
            (position[0] + position[2], model_bus_x),
            (center_y, center_y),
            color="#888888",
            linewidth=FIGURE_LAYOUT["pipeline_linewidth"],
            transform=ax.transAxes,
        )
    ax.plot((model_bus_x, model_bus_x), (0.27, 0.84),
            color="#888888", linewidth=FIGURE_LAYOUT["pipeline_linewidth"],
            transform=ax.transAxes)
    _arrow(ax, (model_bus_x, sr[1] + sr[3] / 2), (sr[0], sr[1] + sr[3] / 2))
    _arrow(
        ax,
        (sr[0] + sr[2] / 2, sr[1]),
        (metrics[0] + metrics[2] - 0.01, metrics[1] + metrics[3]),
    )
    _arrow(
        ax,
        (hr[0] + hr[2] / 2, hr[1]),
        (0.47, metrics[1] + metrics[3]),
        linestyle="--",
        connectionstyle="angle3,angleA=-90,angleB=0",
    )

    _save_figure(fig, "pipeline", output_dir)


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
) -> list[tuple[str, np.ndarray]]:
    """Load six full-image panels and attach metrics to SR outputs only."""
    hr = images.load_hr(case.image_id)
    lr = _nearest_upsample_lr(images.load_lr(case.image_id, condition), hr.shape)
    panels = [(f"HR\nDIV2K {case.image_id}", hr), (lr_label, lr)]
    for method in METHODS:
        sr = images.load_sr(method, condition, case.image_index)
        metrics = runs[(method, condition)].per_image[case.image_index]
        caption = (
            f"{METHOD_LABELS[method]}\n"
            f"{metrics['psnr']:.2f} dB / {metrics['lpips']:.4f}"
        )
        panels.append((caption, sr))
    return panels


def _make_qual_figure(
    name: str,
    rows: Sequence[tuple[QualImage, str, str]],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path,
) -> None:
    """Draw horizontal full-image comparisons, one row per selected case."""
    fig, axes = plt.subplots(
        len(rows),
        len(METHODS) + 2,
        figsize=(TEXT_WIDTH_IN, FIGURE_HEIGHTS_IN[name]),
        squeeze=False,
    )
    for row_index, (case, condition, lr_label) in enumerate(rows):
        panels = _qual_row(case, condition, lr_label, runs, images)
        for column_index, (caption, image) in enumerate(panels):
            axis = axes[row_index, column_index]
            _draw_image(axis, image)
            axis.set_xlabel(caption, fontsize=FIGURE_LAYOUT["qual_metric_fontsize"])

    fig.subplots_adjust(
        left=0.025,
        right=0.99,
        top=0.92,
        bottom=0.06,
        wspace=FIGURE_LAYOUT["qual_wspace"],
        hspace=FIGURE_LAYOUT["qual_hspace"],
    )
    _save_figure(fig, name, output_dir)


def make_qual_x8(
    cases: Sequence[QualImage],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw full-image x8 comparisons for the selected test images."""
    rows = [(case, "x8", r"LR ($\times8$)") for case in cases]
    _make_qual_figure("qual_x8", rows, runs, images, output_dir)


def make_qual_x16(
    cases: Sequence[QualImage],
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw full-image x16 comparisons for the selected test images."""
    rows = [(case, "x16", r"LR ($\times16$)") for case in cases]
    _make_qual_figure("qual_x16", rows, runs, images, output_dir)


def make_qual_noise(
    case: QualImage,
    runs: Mapping[tuple[str, str], RunMetrics],
    images: ImageStore,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Draw full-image comparisons for the same image at all noise levels."""
    rows = [
        (case, condition, f"Noisy LR {CONDITION_LABELS[condition]}")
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


METRIC_AXIS_LABELS = ("PSNR (dB)", "SSIM", "LPIPS (lower is better)")

