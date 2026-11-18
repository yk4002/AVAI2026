#!/usr/bin/env python
# scripts/make_figures_and_tables.py
#
# Generate qualitative comparison figures and the quantitative results table
# from the outputs of run_experiments.py.
#
# Usage:
#   python scripts/make_figures_and_tables.py \
#       --results_dir results/ \
#       --output_dir figures/
#
# WHAT IS IMPLEMENTED:
#   - Reading the summary CSV produced by run_experiments.py.
#   - Writing the LaTeX/Markdown quantitative table.
#   - Locating saved SR images for qualitative comparisons.
#
# TODO(me): implement _make_comparison_figure() to produce the per-image
#   qualitative comparison figures (LR | Bicubic | Deep Unfolding | GAN |
#   Transformer | HR, with PSNR/SSIM annotations).
#   See SISR/utils/visualise.py : create_comparison_fig for inspiration.
#
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Quantitative table
# ---------------------------------------------------------------------------

def _build_latex_table(summary_csv: Path) -> str:
    """Convert the summary CSV to a LaTeX tabular environment."""
    with open(summary_csv) as f:
        rows = list(csv.DictReader(f))

    lines = []
    lines.append(r"\begin{tabular}{llrrr}")
    lines.append(r"\toprule")
    lines.append(r"Method & Condition & PSNR (dB) & SSIM & LPIPS \\")
    lines.append(r"\midrule")

    for r in rows:
        if r.get("status") != "OK":
            continue
        psnr = f"{float(r['mean_psnr']):.2f}" if r.get("mean_psnr") else "--"
        ssim = f"{float(r['mean_ssim']):.4f}" if r.get("mean_ssim") else "--"
        lpips = f"{float(r['mean_lpips']):.4f}" if r.get("mean_lpips") else "--"
        method = r["method"].replace("_", " ").title()
        cond = r["condition"].replace("_", " ")
        lines.append(rf"{method} & {cond} & {psnr} & {ssim} & {lpips} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def _build_markdown_table(summary_csv: Path) -> str:
    """Convert the summary CSV to a Markdown table."""
    with open(summary_csv) as f:
        rows = list(csv.DictReader(f))

    lines = []
    lines.append("| Method | Condition | PSNR (dB) | SSIM | LPIPS |")
    lines.append("|---|---|---:|---:|---:|")

    for r in rows:
        if r.get("status") != "OK":
            continue
        psnr = f"{float(r['mean_psnr']):.2f}" if r.get("mean_psnr") else "--"
        ssim = f"{float(r['mean_ssim']):.4f}" if r.get("mean_ssim") else "--"
        lpips = f"{float(r['mean_lpips']):.4f}" if r.get("mean_lpips") else "--"
        lines.append(f"| {r['method']} | {r['condition']} | {psnr} | {ssim} | {lpips} |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Qualitative comparison figure — TODO(me)
# ---------------------------------------------------------------------------

def _make_comparison_figure(
    image_index: int,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Create a side-by-side comparison figure for one validation image.

    TODO(me): implement this function.
    WHY: qualitative figures are required in the report to show visual differences
         between methods (sharpness, artefacts, texture fidelity).
    INPUT: results_dir must contain subfolders results/<method>/<condition>/images/
    OUTPUT: a PNG figure saved to output_dir/<image_index>_comparison.png

    GUIDANCE:
        For each method, load the saved SR image:
            sr_path = results_dir / method / condition / "images" / f"{image_index:04d}_<method>_<condition>_sr.png"

        Load the HR image:
            hr_path = results_dir / method / condition / "images" / f"{image_index:04d}_hr.png"

        Arrange them in a grid:  LR | Bicubic | Deep Unfolding | GAN | Transformer | HR
        Optionally add PSNR/SSIM annotations below each image.

    REF (SISR): SISR/utils/visualise.py : create_comparison_fig()
        That function does exactly this with matplotlib. You can use it as a
        template, or write a simpler version with cv2.hconcat / cv2.putText.
    """
    raise NotImplementedError(
        "TODO(me): implement _make_comparison_figure() in scripts/make_figures_and_tables.py"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Generate figures and tables from experiment results")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--output_dir", default="figures")
    p.add_argument("--image_indices", nargs="+", type=int, default=[0, 10, 25, 50],
                   help="Validation image indices to include in qualitative figures")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results_dir = ROOT / args.results_dir
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = results_dir / "summary.csv"
    if not summary_csv.exists():
        print(f"Summary CSV not found: {summary_csv}")
        print("Run  python scripts/run_experiments.py  first.")
        sys.exit(1)

    # --- Quantitative tables ---
    latex_table = _build_latex_table(summary_csv)
    md_table = _build_markdown_table(summary_csv)

    (output_dir / "table.tex").write_text(latex_table)
    (output_dir / "table.md").write_text(md_table)
    print(f"LaTeX table  → {output_dir / 'table.tex'}")
    print(f"Markdown table → {output_dir / 'table.md'}")
    print("\nMarkdown preview:")
    print(md_table)

    # --- Qualitative figures ---
    print("\nGenerating qualitative figures...")
    for idx in args.image_indices:
        try:
            _make_comparison_figure(idx, results_dir, output_dir)
            print(f"  [OK] figure for image {idx}")
        except NotImplementedError as e:
            print(f"  [TODO] {e}")
            break  # Only report once
        except Exception as e:
            print(f"  [ERROR] image {idx}: {e}")
