# Noise and downsampling operations used in data preparation and evaluation.

from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F

# Add Gaussian noise (std = sigma_255 / 255) to a float tensor in [0, 1].
# sigma_255 is on the [0, 255] scale (e.g. 5, 10, 25); pass a seeded generator for
# reproducibility. Returns a noisy tensor of the same shape/device, clamped to [0, 1].
def add_gaussian_noise(
    x: torch.Tensor,
    sigma_255: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if sigma_255 == 0.0:
        return x
    sigma = sigma_255 / 255.0
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device) * sigma
    return (x + noise).clamp(0.0, 1.0)

# Bicubic x0.5 downsample (x8 LR -> x16 LR, Experiment C). Accepts [B, 3, H, W]
# or [3, H, W] float32 in [0, 1]; returns the half-size tensor clamped to [0, 1].
def downscale_x2(lr_x8: torch.Tensor) -> torch.Tensor:
    unbatched = lr_x8.dim() == 3
    if unbatched:
        lr_x8 = lr_x8.unsqueeze(0)
    out = F.interpolate(lr_x8, scale_factor=0.5, mode="bicubic", antialias=True)
    out = out.clamp(0.0, 1.0)
    return out.squeeze(0) if unbatched else out
