"""Shared paths, labels, visual styles, and report-generation settings."""
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CHECKPOINTS_DIR = ROOT / "checkpoints"
CONFIGS_DIR = ROOT / "configs"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"

METHODS = ("bicubic", "deep_unfolding", "gan", "swinir")
CONDITIONS = ("x8", "noise_10", "noise_25", "noise_50", "x16")
NOISE_CONDITIONS = ("noise_10", "noise_25", "noise_50")
NOISE_SIGMAS = (0, 10, 25, 50)
METRICS = ("psnr", "ssim", "lpips")
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
EXPECTED_TEST_IMAGES = 100

METHOD_LABELS = {
    "bicubic": "Bicubic",
    "deep_unfolding": "Deep Unfolding",
    "gan": "GAN",
    "swinir": "Transformer",
}
METHOD_COLORS = {
    "bicubic": "#7F7F7F",
    "deep_unfolding": "#0072B2",
    "gan": "#D55E00",
    "swinir": "#009E73",
}
METHOD_MARKERS = {
    "bicubic": "x",
    "deep_unfolding": "o",
    "gan": "s",
    "swinir": "^",
}
METHOD_LINESTYLES = {
    "bicubic": "--",
    "deep_unfolding": "-",
    "gan": "-",
    "swinir": "-",
}
CONDITION_LABELS = {
    "x8": r"$\times8$",
    "noise_10": r"$\sigma=10$",
    "noise_25": r"$\sigma=25$",
    "noise_50": r"$\sigma=50$",
    "x16": r"$\times16$",
}
TEXT_WIDTH_IN = 6.27
PNG_PREVIEW_DPI = 200
SAVE_PAD_IN = 0.02
PARAMETERS_PER_MILLION = 1_000_000
PANEL_LABELS = ("(a)", "(b)", "(c)")
TABLE_METRIC_DECIMALS = {"psnr": 2, "ssim": 4, "lpips": 4}
SUMMARY_TOLERANCE = 0.000051
STANDARD_DEVIATION_DDOF = 0

STYLE_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "text.usetex": False,
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "grid.color": "#B8B8B8",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}

FIGURE_HEIGHTS_IN = {
    "pipeline": 3.00,
    "qual_x8": 4.60,
    "qual_noise": 4.25,
    "qual_x16": 4.60,
    "noise_curves": 2.65,
    "perception_distortion": 3.45,
}
FIGURE_LAYOUT = {
    "panel_label_fontsize": 9,
    "panel_annotation_fontsize": 7.5,
    "qual_metric_fontsize": 7,
    "qual_header_fontsize": 8,
    "pipeline_fontsize": 7.5,
    "pipeline_linewidth": 0.8,
    "grid_alpha": 0.3,
    "qual_wspace": 0.05,
    "qual_hspace": 0.26,
    "qual_noise_wspace": 0.05,
    "qual_noise_hspace": 0.24,
    "noise_legend_y": 1.10,
    "distortion_method_legend_y": 0.98,
}

# Set image_ids to three DIV2K filename stems to pin the qualitative examples.
# Otherwise the examples are selected by mean PSNR across the four methods.
QUAL_CONFIG = {
    "image_ids": None,
    "image_count": 3,
}

