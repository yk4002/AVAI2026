#!/usr/bin/env python
# scripts/make_submission.py
#
# Creates a ZIP archive of all project code for submission.
# Excludes data, checkpoints, outputs, and virtual environments.
#
# Usage:
#   python scripts/make_submission.py [--out submission.zip]
#
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# Directories and file patterns to EXCLUDE from the archive
_EXCLUDE_DIRS = {
    "data", "checkpoints", "results", "logs", "outputs",
    ".venv", "venv", ".git", "__pycache__", ".mypy_cache",
    ".pytest_cache", "wandb", ".ipynb_checkpoints",
}

_EXCLUDE_SUFFIXES = {
    ".pth", ".pt", ".png", ".jpg", ".jpeg", ".bmp",
    ".zip", ".tar", ".gz", ".onnx", ".pyc",
}


def _should_include(path: Path, root: Path) -> bool:
    """Return True if *path* should be included in the submission archive."""
    relative = path.relative_to(root)
    parts = set(relative.parts)

    # Exclude any path that contains an excluded directory name
    if parts & _EXCLUDE_DIRS:
        return False

    # Exclude by file suffix
    if path.suffix.lower() in _EXCLUDE_SUFFIXES:
        return False

    return True


def make_zip(out_path: Path, root: Path = ROOT) -> None:
    """Create *out_path*.zip from all includable files under *root*."""
    files = [
        p for p in root.rglob("*")
        if p.is_file() and _should_include(p, root)
    ]
    files.sort()

    print(f"Creating submission archive: {out_path}")
    print(f"  Files to include: {len(files)}")

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            arcname = f.relative_to(root)
            zf.write(f, arcname)
            print(f"  + {arcname}")

    size_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"\nDone. Archive size: {size_mb:.1f} MB → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Package project code for submission")
    p.add_argument("--out", default="submission.zip",
                   help="Output ZIP filename (default: submission.zip)")
    args = p.parse_args()
    make_zip(ROOT / args.out)
