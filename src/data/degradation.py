# src/data/degradation.py
#
# Degradation utilities:
#   add_gaussian_noise — used in Experiment B (noise impact).
#   downscale_x2       — used in Experiment C (x16 downscaling).
#
from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F


def add_gaussian_noise(
    x: torch.Tensor,
    sigma_255: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add Gaussian noise with standard deviation sigma_255 / 255.

    Args:
        x:          Float tensor in [0, 1], any shape.
        sigma_255:  Noise std on the [0, 255] scale (e.g. 10, 25, 50).
        generator:  Optional seeded generator for reproducibility.
                    Example: torch.Generator().manual_seed(42 + image_index)

    Returns:
        Noisy tensor, same shape and device, clamped to [0, 1].
    """
    if sigma_255 == 0.0:
        return x
    sigma = sigma_255 / 255.0
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device) * sigma
    return (x + noise).clamp(0.0, 1.0)




def downscale_x2(lr_x8: torch.Tensor) -> torch.Tensor:
    """Bicubic ×0.5 downsample: x8 LR → x16 LR (Experiment C).

    Args:
        lr_x8: [B, 3, H, W] or [3, H, W] float32 in [0, 1].

    Returns:
        [B, 3, H//2, W//2] (or [3, H//2, W//2]), clamped to [0, 1].

    ALGORITHM:
        unbatched = lr_x8.dim() == 3
        if unbatched:
            lr_x8 = lr_x8.unsqueeze(0)         # add batch dim
        out = F.interpolate(lr_x8, scale_factor=0.5, mode='bicubic', antialias=True)
        out = out.clamp(0.0, 1.0)
        return out.squeeze(0) if unbatched else out
    """
    unbatched = lr_x8.dim() == 3
    if unbatched:
        lr_x8 = lr_x8.unsqueeze(0)
    out = F.interpolate(lr_x8, scale_factor=0.5, mode="bicubic", antialias=True)
    out = out.clamp(0.0, 1.0)
    return out.squeeze(0) if unbatched else out
