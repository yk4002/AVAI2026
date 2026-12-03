from pathlib import Path
import torch


# Save payload to path, creating parent directories as needed.
def save_checkpoint(path: "Path | str", payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


# Load a checkpoint dict from path onto device. weights_only=False so the
# config dicts stored inside the checkpoint are loaded correctly.
def load_checkpoint(path: "Path | str", device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)
