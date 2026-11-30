#!/usr/bin/env python
"""Generate report tables and figures from cached or freshly evaluated runs."""
from __future__ import annotations

import argparse
import logging

import torch

from report_assets.config import FIGURES_DIR, METHODS, TABLES_DIR
from report_assets.data import (
    ImageStore,
    QualImage,
    ensure_evaluations,
    required_conditions,
    select_qual_images,
)
from report_assets.figures import (
    make_noise_curves,
    make_perception_distortion,
    make_pipeline,
    make_qual_noise,
    make_qual_x16,
    make_qual_x8,
)
from report_assets.style import apply_style
from report_assets.tables import (
    TABLE_FILENAMES,
    write_all_tables,
    write_named_table,
)

LOGGER = logging.getLogger("make_report_assets")
FIGURE_NAMES = (
    "pipeline",
    "qual_x8",
    "qual_noise",
    "qual_x16",
    "noise_curves",
    "perception_distortion",
)
ASSET_NAMES = (*TABLE_FILENAMES, *FIGURE_NAMES)


def _parse_args() -> argparse.Namespace:
    """Parse report-generation options."""
    parser = argparse.ArgumentParser(
        description="Generate all report tables and figures from evaluation results."
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Rerun the evaluations needed for the selected assets.",
    )
    parser.add_argument(
        "--only",
        default="all",
        choices=("all", "tables", "figures", *ASSET_NAMES),
        help="Generate all assets, a group, or one named table/figure.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Evaluation inference device (default: auto).",
    )
    return parser.parse_args()


def _select_device(value: str) -> torch.device:
    """Resolve and validate the selected PyTorch device."""
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was selected, but CUDA is unavailable")
    return torch.device(value)


def _selected_figures(only: str) -> tuple[str, ...]:
    """Resolve selected figure names."""
    if only == "all" or only == "figures":
        return FIGURE_NAMES
    return (only,) if only in FIGURE_NAMES else ()


def _selected_tables(only: str) -> tuple[str, ...]:
    """Resolve selected table names."""
    if only == "all" or only == "tables":
        return TABLE_FILENAMES
    return (only,) if only in TABLE_FILENAMES else ()


def main() -> None:
    """Generate requested evaluations, tables, and figures."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    args = _parse_args()
    apply_style()
    device = _select_device(args.device)
    LOGGER.info("Using device %s", device)

    conditions, require_images = required_conditions(args.only)
    selected_methods = METHODS
    runs = ensure_evaluations(
        methods=selected_methods,
        conditions=conditions,
        recompute=args.recompute,
        require_images=require_images,
        device=device,
    )

    figures = _selected_figures(args.only)
    tables = _selected_tables(args.only)
    need_qualitative = any(
        name in figures for name in ("qual_x8", "qual_noise", "qual_x16")
    )
    cases: list[QualImage] = []
    images = None
    if need_qualitative:
        images = ImageStore()
        cases = select_qual_images(images, runs)

    if "pipeline" in figures:
        make_pipeline(FIGURES_DIR)
    if "qual_x8" in figures:
        if images is None:
            raise RuntimeError("Qualitative assets require image data")
        make_qual_x8(cases, runs, images, FIGURES_DIR)
    if "qual_noise" in figures:
        if images is None or not cases:
            raise RuntimeError("Qualitative noise figure requires a selected test image")
        make_qual_noise(cases[0], runs, images, FIGURES_DIR)
    if "qual_x16" in figures:
        if images is None:
            raise RuntimeError("Qualitative assets require image data")
        make_qual_x16(cases, runs, images, FIGURES_DIR)
    if "noise_curves" in figures:
        make_noise_curves(runs, FIGURES_DIR)
    if "perception_distortion" in figures:
        make_perception_distortion(runs, FIGURES_DIR)

    if args.only in ("all", "tables"):
        write_all_tables(runs, TABLES_DIR)
    else:
        for name in tables:
            write_named_table(name, runs, TABLES_DIR)

    LOGGER.info("Report assets are ready in %s and %s", FIGURES_DIR, TABLES_DIR)


if __name__ == "__main__":
    main()
