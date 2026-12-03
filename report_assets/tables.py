# Booktabs-only LaTeX table generation.
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import yaml

from report_assets.config import (
    CONFIGS_DIR,
    METHODS,
    METHOD_LABELS,
    PARAMETERS_PER_MILLION,
    TABLES_DIR,
    TABLE_METRIC_DECIMALS,
)
from report_assets.metrics import RunMetrics

LOGGER = logging.getLogger(__name__)
TABLE_METHOD_ORDER = ("bicubic", "deep_unfolding", "gan", "swinir")
TRAINED_METHOD_ORDER = ("deep_unfolding", "gan", "swinir")
PARADIGMS = {
    "bicubic": "Interpolation baseline",
    "deep_unfolding": "Unrolled optimization",
    "gan": "Adversarial CNN",
    "swinir": "Transformer",
}
METHOD_CONFIG_STEMS = {
    "bicubic": "bicubic",
    "deep_unfolding": "deep_unfolding",
    "gan": "gan",
    "swinir": "swinir",
}
METRIC_DIRECTIONS = {"psnr": "max", "ssim": "max", "lpips": "min"}
TABLE_FILENAMES = ("hyperparams", "overview", "x8", "noise", "x16")


# Load one model/scale YAML config (must be a mapping).
def _read_config(method: str, scale: int) -> dict:
    path = CONFIGS_DIR / f"{METHOD_CONFIG_STEMS[method]}_x{scale}.yaml"
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return config


# Format x8/x16 values in a compact, dependency-free LaTeX cell.
def _shortstack(values: list[tuple[int, str]]) -> str:
    return r"\shortstack[l]{" + r"\\ ".join(
        rf"$\times{scale}$: {value}" for scale, value in values
    ) + "}"


# Format a learning rate in compact scientific notation.
def _learning_rate(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


# Describe the configured LR schedule.
def _schedule(method: str, scale: int, config: dict) -> str:
    if method == "swinir" and scale == 8:
        return "--"
    schedule = config.get("training", {}).get("lr_scheduler")
    if not schedule:
        return "Constant"
    if schedule.get("type") == "step":
        fraction = float(schedule.get("step_fraction", 0.5))
        gamma = float(schedule.get("gamma", 0.5))
        return rf"StepLR at {fraction:.0%}, $\gamma={gamma:g}$"
    return str(schedule.get("type", "Configured"))


# Describe total iterations and the GAN phase split, when applicable.
def _iterations(method: str, config: dict) -> str:
    training = config.get("training", {})
    if "total_iters" not in training:
        return "--"
    total = int(training["total_iters"])
    if method == "gan":
        pretrain = int(training["pretrain_iters"])
        return f"{total:,} ({pretrain:,} pretrain + {total - pretrain:,} adversarial)"
    return f"{total:,}"


# Describe the actual model initialisation for a scale.
def _initialisation(method: str, scale: int, config: dict) -> str:
    model_config = config.get("model", {})
    if model_config.get("init_from"):
        return "Fine-tuned from x8"
    if method == "swinir" and scale == 8:
        return "Official pretrained"
    return "From scratch"


# Derive the LR patch size from the configured HR patch and scale.
def _lr_patch_size(config: dict) -> str:
    dataset = config.get("dataset", {})
    patch_size = dataset.get("patch_size")
    scale = dataset.get("scale")
    if patch_size is None or scale is None:
        return "--"
    return str(int(patch_size) // int(scale))


# Describe the optimizer used by the training implementation.
def _optimizer(method: str, scale: int) -> str:
    if method == "swinir" and scale == 8:
        return "Pretrained (no training)"
    if method == "gan":
        return "Adam (G and D)"
    return "Adam"


# Format one or two configured learning rates (GAN has separate G and D rates).
def _learning_rate_cell(method: str, config: dict) -> str:
    training = config.get("training", {})
    if method == "gan":
        return (
            f"G: {_learning_rate(float(training['g_learning_rate']))}; "
            f"D: {_learning_rate(float(training['d_learning_rate']))}"
        )
    if "learning_rate" not in training:
        return "--"
    return _learning_rate(float(training["learning_rate"]))


# Describe the training objective (loss) from the config.
def _loss(method: str, config: dict, scale: int) -> str:
    if method == "swinir" and scale == 8:
        return "Pretrained (no training)"
    if method != "gan":
        return r"$L_1$"
    weights = config["model"]["loss_weights"]
    return (
        rf"$L_1 + {float(weights['perceptual']):g}L_{{\mathrm{{perc}}}}"
        rf" + {float(weights['adversarial']):g}L_{{\mathrm{{adv}}}}$"
    )


# Write the paired-scale (x8/x16) training-settings table for the three learned methods.
def write_hyperparameters(output_dir: Path = TABLES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = (
        "Initialisation",
        "LR patch size",
        "Batch size",
        "Optimiser",
        "Learning rate",
        "LR schedule",
        "Iterations",
        "Loss",
    )
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r" & Deep Unfolding & GAN & Transformer \\",
        r"\midrule",
    ]
    for row_label in rows:
        cells: list[str] = []
        for method in TRAINED_METHOD_ORDER:
            values = []
            for scale in (8, 16):
                config = _read_config(method, scale)
                if row_label == "Batch size":
                    value = str(config.get("training", {}).get("batch_size", "--"))
                elif row_label in ("LR patch size", "LR schedule", "Iterations"):
                    if row_label == "LR patch size":
                        value = _lr_patch_size(config)
                    elif row_label == "LR schedule":
                        value = _schedule(method, scale, config)
                    else:
                        value = _iterations(method, config)
                elif row_label == "Initialisation":
                    value = _initialisation(method, scale, config)
                elif row_label == "Optimiser":
                    value = _optimizer(method, scale)
                elif row_label == "Learning rate":
                    value = _learning_rate_cell(method, config)
                else:
                    if row_label == "Loss":
                        value = _loss(method, config, scale)
                    else:
                        value = "--"
                values.append((scale, value))
            cells.append(_shortstack(values))
        lines.append(f"{row_label} & " + " & ".join(cells) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path = output_dir / "hyperparams.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# Count all model parameters (in millions) via sum(p.numel()) for each method and scale.
def _parameter_counts() -> dict[str, dict[int, float]]:
    from src.models import build_model

    counts: dict[str, dict[int, float]] = {}
    for method in METHODS:
        counts[method] = {}
        for scale in (8, 16):
            config = _read_config(method, scale)
            model = build_model(method, config["model"])
            counts[method][scale] = sum(
                parameter.numel() for parameter in model.parameters()
            ) / PARAMETERS_PER_MILLION
            del model
    return counts


# Write the overview table: model paradigms and x8/x16 parameter counts.
def write_overview(output_dir: Path = TABLES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = _parameter_counts()
    lines = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Method & Paradigm & Params (M), $\times8$ & Params (M), $\times16$ \\",
        r"\midrule",
    ]
    for method in TABLE_METHOD_ORDER:
        values = counts[method]
        lines.append(
            f"{METHOD_LABELS[method]} & {PARADIGMS[method]} & "
            f"{values[8]:.2f} & {values[16]:.2f} "
            + r"\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path = output_dir / "overview.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# Shade a LaTeX cell green for the best value and red for the worst.
def _shade_cell(value: float, best: float, worst: float, text: str) -> str:
    best_match = value == best
    worst_match = value == worst
    if best_match and worst_match:
        color = "green!20"
    elif best_match:
        color = "green!20"
    elif worst_match:
        color = "red!20"
    else:
        return text
    return rf"\cellcolor{{{color}}}{{{text}}}"


# Format a metric to the report's per-metric decimal precision.
def _format_metric(value: float, metric: str) -> str:
    return f"{value:.{TABLE_METRIC_DECIMALS[metric]}f}"


def _metric_row(
    runs: Mapping[tuple[str, str], RunMetrics],
    condition: str,
    metric: str,
    include_std: bool,
) -> dict[str, tuple[float, str]]:
    # Build per-method (value, shaded-LaTeX-cell) pairs for one condition and metric.
    summaries = {
        method: runs[(method, condition)].summary(metric)
        for method in TABLE_METHOD_ORDER
    }
    mean_values = {method: value.mean for method, value in summaries.items()}
    best = (
        max(mean_values.values())
        if METRIC_DIRECTIONS[metric] == "max"
        else min(mean_values.values())
    )
    worst = (
        min(mean_values.values())
        if METRIC_DIRECTIONS[metric] == "max"
        else max(mean_values.values())
    )
    result: dict[str, tuple[float, str]] = {}
    for method, summary in summaries.items():
        text = _format_metric(summary.mean, metric)
        if include_std:
            text += rf" $\pm$ {_format_metric(summary.std, metric)}"
        result[method] = (
            summary.mean,
            _shade_cell(
                summary.mean,
                best,
                worst,
                text,
            ),
        )
    return result


def write_x8_table(
    runs: Mapping[tuple[str, str], RunMetrics],
    output_dir: Path = TABLES_DIR,
) -> Path:
    # Write the x8 table: mean +/- standard-deviation metrics over the test images.
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = {
        metric: _metric_row(runs, "x8", metric, include_std=True)
        for metric in ("psnr", "ssim", "lpips")
    }
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & PSNR (dB) $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\",
        r"\midrule",
    ]
    for method in TABLE_METHOD_ORDER:
        cells = [metric_rows[metric][method][1] for metric in ("psnr", "ssim", "lpips")]
        lines.append(f"{METHOD_LABELS[method]} & " + " & ".join(cells) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path = output_dir / "x8.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_noise_table(
    runs: Mapping[tuple[str, str], RunMetrics],
    output_dir: Path = TABLES_DIR,
) -> Path:
    # Write the noise table: mean metrics for each of the three x8 noise levels.
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{lccc ccc ccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{$\sigma=5$} & "
        r"\multicolumn{3}{c}{$\sigma=10$} & "
        r"\multicolumn{3}{c}{$\sigma=25$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Method & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & "
        r"PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & "
        r"PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\",
        r"\midrule",
    ]
    for method in TABLE_METHOD_ORDER:
        cells = []
        for condition in ("noise_5", "noise_10", "noise_25"):
            cells.extend(
                _metric_row(runs, condition, metric, include_std=False)[method][1]
                for metric in ("psnr", "ssim", "lpips")
            )
        lines.append(f"{METHOD_LABELS[method]} & " + " & ".join(cells) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path = output_dir / "noise.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# Describe the x16 adaptation (fine-tuned vs retrained) from the checked-in configs.
def _adaptation(method: str) -> str:
    if method == "bicubic":
        return "--"
    config = _read_config(method, 16)
    if config.get("model", {}).get("init_from"):
        return "Fine-tuned"
    return "Retrained"


def write_x16_table(
    runs: Mapping[tuple[str, str], RunMetrics],
    output_dir: Path = TABLES_DIR,
) -> Path:
    # Write the x16 table: x8/x16 metric comparisons plus each method's adaptation type.
    output_dir.mkdir(parents=True, exist_ok=True)
    values = {
        (condition, metric): _metric_row(runs, condition, metric, include_std=False)
        for condition in ("x8", "x16")
        for metric in ("psnr", "ssim", "lpips")
    }
    lines = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r" & $\times16$ adaptation & \multicolumn{2}{c}{PSNR (dB)} & "
        r"\multicolumn{2}{c}{SSIM} & \multicolumn{2}{c}{LPIPS} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Method & & $\times8$ & $\times16$ & $\times8$ & $\times16$ & "
        r"$\times8$ & $\times16$ \\",
        r"\midrule",
    ]
    for method in TABLE_METHOD_ORDER:
        cells = [METHOD_LABELS[method], _adaptation(method)]
        for metric in ("psnr", "ssim", "lpips"):
            for condition in ("x8", "x16"):
                cells.append(values[(condition, metric)][method][1])
        lines.append(" & ".join(cells) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path = output_dir / "x16.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_all_tables(
    runs: Mapping[tuple[str, str], RunMetrics],
    output_dir: Path = TABLES_DIR,
) -> list[Path]:
    # Write all five report tables.
    paths = [
        write_hyperparameters(output_dir),
        write_overview(output_dir),
        write_x8_table(runs, output_dir),
        write_noise_table(runs, output_dir),
        write_x16_table(runs, output_dir),
    ]
    for path in paths:
        LOGGER.info("Wrote table %s", path)
    return paths


def write_named_table(
    name: str,
    runs: Mapping[tuple[str, str], RunMetrics],
    output_dir: Path = TABLES_DIR,
) -> Path:
    # Write one named report table (hyperparams/overview/x8/noise/x16).
    writers = {
        "hyperparams": lambda: write_hyperparameters(output_dir),
        "overview": lambda: write_overview(output_dir),
        "x8": lambda: write_x8_table(runs, output_dir),
        "noise": lambda: write_noise_table(runs, output_dir),
        "x16": lambda: write_x16_table(runs, output_dir),
    }
    try:
        path = writers[name]()
    except KeyError as error:
        raise ValueError(f"Unknown table: {name}") from error
    LOGGER.info("Wrote table %s", path)
    return path

