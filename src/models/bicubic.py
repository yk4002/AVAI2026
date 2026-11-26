from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class BicubicBaseline(nn.Module):
    """Bicubic upsampling baseline (the non-learned reference method)."""

    def __init__(self, scale: int = 8) -> None:
        super().__init__()
        self._scale = scale

    @classmethod
    def from_config(cls, cfg: dict) -> "BicubicBaseline":
        """Instantiate from the ``model:`` section of a YAML config."""
        return cls(scale=cfg.get("scale", 8))

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        """Bicubic-upscale an LR image by the configured scale, clamped to [0, 1]."""
        return F.interpolate(
            lr, scale_factor=float(self._scale), mode="bicubic", antialias=True
        ).clamp(0.0, 1.0)

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        """Run inference at the given scale (bicubic upscale, clamped to [0, 1])."""
        return F.interpolate(
            lr, scale_factor=float(scale), mode="bicubic", antialias=True
        ).clamp(0.0, 1.0)