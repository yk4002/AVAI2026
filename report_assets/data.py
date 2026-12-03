# Evaluation caching and image loading for report generation.
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import cv2
import numpy as np
import torch
import yaml

from report_assets.config import (
    CHECKPOINTS_DIR,
    CONDITIONS,
    CONFIGS_DIR,
    DATA_DIR,
    EXPECTED_TEST_IMAGES,
    IMAGE_EXTENSIONS,
    METHODS,
    NOISE_CONDITIONS,
    QUAL_NOISE_CONDITION,
    QUAL_CONFIG,
    RESULTS_DIR,
    SUMMARY_TOLERANCE,
)
from report_assets.metrics import RunMetrics

LOGGER = logging.getLogger(__name__)


# One selected DIV2K image for the qualitative figures.
@dataclass(frozen=True)
class QualImage:
    image_id: str
    image_index: int


def _read_metric_rows(
    csv_path: Path,
    method: str,
    condition: str,
    expected_count: int,
) -> RunMetrics:
    # Load and validate one per-image evaluate CSV (columns, duplicates, finiteness,
    # and that exactly indices 0..expected_count-1 are present).
    if not csv_path.is_file():
        raise FileNotFoundError(f"Per-image metrics not found: {csv_path}")

    per_image: dict[int, dict[str, float]] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image_index", "condition", "model", "psnr", "ssim", "lpips"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        for row in reader:
            image_index = int(row["image_index"])
            if image_index in per_image:
                raise ValueError(f"Duplicate image_index {image_index} in {csv_path}")
            if row["condition"] != condition or row["model"] != method:
                raise ValueError(
                    f"Unexpected evaluate row in {csv_path}: "
                    f"{row['model']}/{row['condition']}"
                )
            metrics = {name: float(row[name]) for name in ("psnr", "ssim", "lpips")}
            if not all(np.isfinite(value) for value in metrics.values()):
                raise ValueError(f"Non-finite metric in {csv_path}, image {image_index}")
            per_image[image_index] = metrics

    expected_indices = set(range(expected_count))
    if set(per_image) != expected_indices:
        raise ValueError(
            f"{csv_path} contains image indices {sorted(per_image)}, "
            f"expected 0..{expected_count - 1}"
        )
    return RunMetrics(method, condition, per_image)


def _cache_is_complete(
    output_dir: Path,
    method: str,
    condition: str,
    require_images: bool,
) -> bool:
    # Check that cached metrics (and, if require_images, every SR PNG) are complete.
    try:
        _read_metric_rows(
            output_dir / "results.csv",
            method,
            condition,
            EXPECTED_TEST_IMAGES,
        )
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False

    if not require_images:
        return True
    return all(
        (output_dir / "images" / f"{index:04d}_{method}_{condition}_SR.png").is_file()
        for index in range(EXPECTED_TEST_IMAGES)
    )


# Read one model configuration (must be a YAML mapping).
def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


# Resolve the correct scale config and checkpoint for one evaluation (bicubic has none).
def _evaluation_config(method: str, condition: str, data_dir: Path) -> tuple[dict, Path | None]:
    scale = 16 if condition == "x16" else 8
    if method == "bicubic":
        config_path = CONFIGS_DIR / f"bicubic_x{scale}.yaml"
        checkpoint = None
    else:
        config_path = CONFIGS_DIR / f"{method}_x{scale}.yaml"
        from scripts.run_experiments import _find_checkpoint

        checkpoint = _find_checkpoint(CHECKPOINTS_DIR, method, condition)
    config = _load_yaml(config_path)
    config["dataset"]["root"] = str(data_dir)
    return config, checkpoint


def ensure_evaluations(
    methods: Iterable[str],
    conditions: Iterable[str],
    recompute: bool,
    require_images: bool,
    device: torch.device,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[tuple[str, str], RunMetrics]:
    # Run missing evaluations (or reuse complete cached evaluate outputs) for every
    # (method, condition) and return the loaded per-run metrics.
    from scripts.evaluate import evaluate

    runs: dict[tuple[str, str], RunMetrics] = {}
    for method in methods:
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        for condition in conditions:
            if condition not in CONDITIONS:
                raise ValueError(f"Unknown condition: {condition}")
            output_dir = results_dir / method / condition
            cache_ready = _cache_is_complete(
                output_dir,
                method,
                condition,
                require_images=require_images,
            )
            if recompute or not cache_ready:
                LOGGER.info(
                    "%s evaluation %s/%s",
                    "Recomputing" if recompute else "Creating missing",
                    method,
                    condition,
                )
                config, checkpoint = _evaluation_config(method, condition, data_dir)
                evaluate(
                    cfg=config,
                    checkpoint_path=checkpoint,
                    condition=condition,
                    output_dir=output_dir,
                    device=device,
                    split="test",
                )
            else:
                LOGGER.info("Using cached evaluation %s/%s", method, condition)

            if require_images and not _cache_is_complete(
                output_dir,
                method,
                condition,
                require_images=True,
            ):
                raise RuntimeError(
                    f"Evaluation cache is incomplete after evaluation: {output_dir}"
                )
            runs[(method, condition)] = _read_metric_rows(
                output_dir / "results.csv",
                method,
                condition,
                EXPECTED_TEST_IMAGES,
            )
            _verify_evaluate_summary(output_dir, runs[(method, condition)])
    return runs


# Cross-check per-image means against evaluate's four-decimal summary file.
def _verify_evaluate_summary(output_dir: Path, run: RunMetrics) -> None:
    summary_path = output_dir / "results_summary.txt"
    if not summary_path.is_file():
        LOGGER.warning("No evaluate summary to cross-check at %s", summary_path)
        return
    reported: dict[str, float] = {}
    with summary_path.open(encoding="utf-8") as handle:
        for line in handle:
            label, separator, value = line.partition(":")
            metric = label.removeprefix("Mean ").strip().lower()
            if separator and metric in ("psnr", "ssim", "lpips"):
                reported[metric] = float(value.strip().split()[0])
    for metric in ("psnr", "ssim", "lpips"):
        if metric not in reported:
            raise ValueError(f"{summary_path} is missing the {metric} mean")
        actual = run.summary(metric).mean
        if abs(actual - reported[metric]) > SUMMARY_TOLERANCE:
            raise ValueError(
                f"Per-image {metric} mean for {run.method}/{run.condition} "
                f"({actual:.8f}) differs from evaluate's summary "
                f"({reported[metric]:.4f})"
            )


# Load HR, degraded LR, and saved SR images by DIV2K image ID.
class ImageStore:

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        results_dir: Path = RESULTS_DIR,
        expected_count: int = EXPECTED_TEST_IMAGES,
    ) -> None:
        self.data_dir = data_dir
        self.results_dir = results_dir
        hr_dir = data_dir / "DIV2K_valid_HR"
        if not hr_dir.is_dir():
            raise FileNotFoundError(f"DIV2K HR directory not found: {hr_dir}")
        self.hr_paths = sorted(
            path
            for path in hr_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(self.hr_paths) != expected_count:
            raise ValueError(
                f"Expected {expected_count} validation HR images in {hr_dir}, "
                f"found {len(self.hr_paths)}"
            )
        self._indices = {path.stem: index for index, path in enumerate(self.hr_paths)}

    # Read an image as RGB uint8.
    @staticmethod
    def _read_rgb(path: Path) -> np.ndarray:
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Resolve a DIV2K filename stem to the evaluate image index.
    def image_index(self, image_id: str) -> int:
        try:
            return self._indices[image_id]
        except KeyError as error:
            raise KeyError(f"Unknown DIV2K validation image ID: {image_id}") from error

    # Resolve an evaluate image index to its HR filename stem.
    def image_id(self, image_index: int) -> str:
        if image_index < 0 or image_index >= len(self.hr_paths):
            raise IndexError(f"Invalid test image index: {image_index}")
        return self.hr_paths[image_index].stem

    # Load the selected full-resolution reference image.
    def load_hr(self, image_id: str) -> np.ndarray:
        index = self.image_index(image_id)
        return self._read_rgb(self.hr_paths[index])

    # Load the corresponding x8, noisy x8, or x16 LR input.
    def load_lr(self, image_id: str, condition: str) -> np.ndarray:
        if condition == "x8":
            directory = "DIV2K_valid_LR_x8"
            scale = 8
        elif condition == "x16":
            directory = "DIV2K_valid_LR_x16"
            scale = 16
        elif condition.startswith("noise_"):
            directory = f"DIV2K_valid_LR_{condition}"
            scale = 8
        else:
            raise ValueError(f"Unsupported LR condition: {condition}")
        hr_path = self.hr_paths[self.image_index(image_id)]
        lr_path = self.data_dir / directory / f"{hr_path.stem}x{scale}{hr_path.suffix}"
        return self._read_rgb(lr_path)

    # Load one saved SR image from evaluate.
    def load_sr(self, method: str, condition: str, image_index: int) -> np.ndarray:
        path = (
            self.results_dir
            / method
            / condition
            / "images"
            / f"{image_index:04d}_{method}_{condition}_SR.png"
        )
        return self._read_rgb(path)


def select_qual_images(
    images: ImageStore,
    x8_runs: Mapping[tuple[str, str], RunMetrics],
) -> list[QualImage]:
    # Select the configured images, or evenly-spaced PSNR-ranked examples, for the
    # qualitative figures.
    configured_ids = QUAL_CONFIG["image_ids"]
    if configured_ids is None:
        mean_scores: list[tuple[float, int]] = []
        for image_index in range(EXPECTED_TEST_IMAGES):
            scores = [
                x8_runs[(method, "x8")].per_image[image_index]["psnr"]
                for method in METHODS
            ]
            mean_scores.append((float(np.mean(scores)), image_index))
        ranked_indices = [index for _, index in sorted(mean_scores)]
        image_count = int(QUAL_CONFIG["image_count"])
        if image_count < 1 or image_count > len(ranked_indices):
            raise ValueError(f"Invalid QUAL_CONFIG.image_count: {image_count}")
        positions = np.linspace(0, len(ranked_indices) - 1, image_count, dtype=int)
        selected_indices = [ranked_indices[int(position)] for position in positions]
    else:
        selected_indices = [images.image_index(str(image_id)) for image_id in configured_ids]
        if len(selected_indices) != int(QUAL_CONFIG["image_count"]):
            raise ValueError(
                f"QUAL_CONFIG.image_ids must contain {QUAL_CONFIG['image_count']} IDs"
            )

    if len(set(selected_indices)) != len(selected_indices):
        raise ValueError("QUAL_CONFIG.image_ids must be unique")
    cases = [
        QualImage(images.image_id(index), index)
        for index in selected_indices
    ]
    for case in cases:
        LOGGER.info("Qualitative image %s (index %d)", case.image_id, case.image_index)
    return cases


# Return the evaluation conditions a given asset selector needs, and whether saved
# SR images are required.
def required_conditions(only: str) -> tuple[tuple[str, ...], bool]:
    if only == "x8":
        return ("x8",), False
    if only in ("qual_x8",):
        return ("x8",), True
    if only == "noise":
        return NOISE_CONDITIONS, False
    if only == "qual_noise":
        return ("x8", QUAL_NOISE_CONDITION), True
    if only == "x16":
        return ("x8", "x16"), False
    if only == "qual_x16":
        return ("x8", "x16"), True
    if only == "noise_curves":
        return ("x8", *NOISE_CONDITIONS), False
    if only == "perception_distortion":
        return ("x8",), False
    if only in ("tables", "figures", "all"):
        return CONDITIONS, only != "tables"
    if only in ("hyperparams", "overview"):
        return (), False
    raise ValueError(f"Unknown report asset selector: {only}")

