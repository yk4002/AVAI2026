from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# Bicubic upsampling baseline (the non-learned reference method).
class BicubicBaseline(nn.Module):

    def __init__(self, scale: int = 8) -> None:
        super().__init__()
        self._scale = scale

    # Instantiate from the model: section of a YAML config.
    @classmethod
    def from_config(cls, cfg: dict) -> "BicubicBaseline":
        return cls(scale=cfg.get("scale", 8))

    # Bicubic-upscale an LR image by the configured scale, clamped to [0, 1].
    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            lr, scale_factor=float(self._scale), mode="bicubic", antialias=True
        ).clamp(0.0, 1.0)

    # Run inference at the given scale (bicubic upscale, clamped to [0, 1]).
    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        return F.interpolate(
            lr, scale_factor=float(scale), mode="bicubic", antialias=True
        ).clamp(0.0, 1.0)