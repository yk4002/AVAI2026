# src/utils/checkpoint.py
#
# Thin wrappers around torch.save / torch.load.
# The caller decides what goes into the payload dict (see scripts/train.py).
#
from pathlib import Path
import torch


def save_checkpoint(path: "Path | str", payload: dict) -> None:
    """Save *payload* to *path*, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: "Path | str", device: torch.device) -> dict:
    """Load a checkpoint dict from *path* onto *device*.

    Uses weights_only=False so that arbitrary config dicts stored inside
    the checkpoint are loaded correctly.
    """
    return torch.load(path, map_location=device, weights_only=False)
