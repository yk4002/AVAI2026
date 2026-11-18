# src/data/degradation.py
#
# Degradation utilities for Experiments B (noise) and C (x16 downscale).
#
# add_gaussian_noise  — PORTED from SISR/utils/degrade.py (student-written).
#   Change: added *generator* parameter for reproducible evaluation noise.
#
# gen_mixed_kernel    — PORTED from SISR/utils/degrade.py (student-written).
#   Used by DIV2KDataset in "online" mode (deep unfolding training).
#   No changes.
#
# downscale_x2        — NEW, TODO(me). Creates x16 LR from x8 LR (Experiment C).
#
# make_identity_kernel — NEW. Neutral kernel for deep unfolding validation.
#
from __future__ import annotations
from typing import Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Noise — ported from SISR/utils/degrade.py : add_gaussian_noise
# ---------------------------------------------------------------------------

def add_gaussian_noise(
    x: torch.Tensor,
    sigma_255: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add Gaussian noise with standard deviation sigma_255 / 255 to a [0, 1] tensor.

    Args:
        x:          Float tensor in [0, 1], any shape.
        sigma_255:  Noise standard deviation on the [0, 255] scale.
                    Use sigma_255 = 0 for no noise (returns x unchanged).
                    Suggested sweep for Experiment B: {0, 10, 25, 50}.
        generator:  Optional torch.Generator for reproducibility.
                    Pass a seeded generator when evaluating so that the same
                    noise is applied every time you evaluate a given image.
                    Example:
                        g = torch.Generator().manual_seed(42 + image_index)
                        lr_noisy = add_gaussian_noise(lr, 25.0, generator=g)

    Returns:
        Noisy tensor, same shape and device as *x*, clamped to [0, 1].

    DESIGN CHOICES YOU MUST DOCUMENT IN YOUR REPORT:
        - Sigma is defined on the [0, 255] scale in configs (more intuitive)
          but divided by 255 internally so it matches the [0, 1] tensor range.
        - Noise is added AFTER any normalisation to [0, 1] (not to uint8 images).
        - Output is clamped to [0, 1]; this is a form of quantisation that makes
          the noise distribution slightly non-Gaussian at the extremes.
        - For evaluation the generator must be seeded per image for reproducibility.
    """
    if sigma_255 == 0.0:
        return x
    sigma = sigma_255 / 255.0
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device) * sigma
    return (x + noise).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Downscale for Experiment C — TODO(me)
# ---------------------------------------------------------------------------

def downscale_x2(lr_x8: torch.Tensor) -> torch.Tensor:
    """Downsample an x8 LR image by ×2 to produce the x16 LR input.

    Args:
        lr_x8: LR tensor [B, 3, H, W] or [3, H, W] in [0, 1],
               where H = H_hr / 8 and W = W_hr / 8.

    Returns:
        lr_x16: tensor of shape [B, 3, H//2, W//2] (or [3, H//2, W//2]),
                same dtype and device.  Values in [0, 1].

    TODO(me): implement the ×2 bicubic downsample.
    WHY: Experiment C requires a further-downscaled LR image; models must then
         upscale ×16 relative to the original HR.
    INPUT:  [B, 3, H, W] or [3, H, W]  float32  [0, 1]
    OUTPUT: [B, 3, H//2, W//2] or [3, H//2, W//2]  float32  [0, 1]

    DESIGN CHOICES TO DOCUMENT:
        - Use torch.nn.functional.interpolate with mode='bicubic' and
          antialias=True to match the standard bicubic convention.
          Alternatively use antialias=False to match cv2.INTER_CUBIC (SISR convention).
          PICK ONE and record it in docs/CONVENTIONS.md.
        - Clamp output to [0, 1] after bicubic (bicubic can produce slight over/undershoot).
        - If input is [3, H, W], unsqueeze a batch dim first, then squeeze back.

    REF (SISR): SISR/utils/visualise.py : bicubic_downsample (uses cv2.INTER_CUBIC).
    WHAT IS DIFFERENT: here we operate on float32 tensors, not uint8 numpy arrays,
        so we use F.interpolate rather than cv2.resize.

    EXAMPLE IMPLEMENTATION SKETCH (delete before submitting):
        import torch.nn.functional as F
        unbatched = lr_x8.dim() == 3
        if unbatched:
            lr_x8 = lr_x8.unsqueeze(0)
        out = F.interpolate(lr_x8, scale_factor=0.5, mode='bicubic', antialias=True)
        out = out.clamp(0.0, 1.0)
        return out.squeeze(0) if unbatched else out
    """
    raise NotImplementedError(
        "TODO(me): implement downscale_x2 in src/data/degradation.py\n"
        "See the docstring above for the design choices you must make and document."
    )


# ---------------------------------------------------------------------------
# Kernel utilities — ported from SISR/utils/degrade.py (student-written)
# ---------------------------------------------------------------------------

def make_identity_kernel(kernel_size: int = 25) -> torch.Tensor:
    """Return an identity (delta) kernel of size *kernel_size* × *kernel_size*.

    Shape: [1, kernel_size, kernel_size]. Used in deep unfolding validation:
    passing an identity kernel + sigma=0 tells the model "assume no blur, no noise",
    which is the best approximation for a bicubic degradation that USRNet can use.
    See SISR/data/usrnet_dataset.py : USRNetValidationDataset.__init__ for reference.
    """
    k = torch.zeros(kernel_size, kernel_size)
    k[kernel_size // 2, kernel_size // 2] = 1.0
    return k.unsqueeze(0)  # [1, k, k]


def gen_isotropic_gaussian(k_size: int = 25, sigma: float = 1.6) -> torch.Tensor:
    """Normalised isotropic 2D Gaussian kernel of size k_size × k_size."""
    ax = torch.arange(k_size) - (k_size - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / (kernel.sum() + 1e-8)


def gen_anisotropic_gaussian(
    k_size: int = 25,
    sigma_x: float = 1.6,
    sigma_y: float = 1.6,
    theta: float = 0.0,
) -> torch.Tensor:
    """Normalised anisotropic 2D Gaussian kernel (PSF)."""
    ax = torch.arange(k_size) - (k_size - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    theta_rad = torch.deg2rad(torch.tensor(theta))
    cos_t, sin_t = torch.cos(theta_rad), torch.sin(theta_rad)
    x_rot = cos_t * xx + sin_t * yy
    y_rot = -sin_t * xx + cos_t * yy
    kernel = torch.exp(
        -((x_rot ** 2) / (2 * sigma_x ** 2) + (y_rot ** 2) / (2 * sigma_y ** 2))
    )
    return kernel / (kernel.sum() + 1e-8)


def gen_motion_blur(direction: float, k_size: int = 25, length: float = 5.0) -> torch.Tensor:
    """Normalised motion blur kernel."""
    ax = torch.arange(k_size) - (k_size - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    direction_rad = torch.deg2rad(torch.tensor(direction))
    cos_t, sin_t = torch.cos(direction_rad), torch.sin(direction_rad)
    t = cos_t * xx + sin_t * yy
    dist = -sin_t * xx + cos_t * yy
    mask = (t.abs() <= (length / 2.0)) & (dist.abs() <= 0.5)
    kernel = mask.float()
    if kernel.sum() == 0:
        kernel[k_size // 2, k_size // 2] = 1.0
    return kernel / (kernel.sum() + 1e-8)


def gen_mixed_kernel(
    k_size: int = 25,
    iso_sigma_range: Tuple[float, float] = (0.7, 2.0),
    aniso_sigma_range: Tuple[float, float] = (0.7, 2.0),
    motion_length_range: Tuple[float, float] = (3.0, 9.0),
    weights: Tuple[float, float, float] = (0.2, 0.75, 0.05),
) -> torch.Tensor:
    """Sample one blur kernel type by weighted probability.

    Probabilities (default): 20% isotropic Gaussian, 75% anisotropic Gaussian,
    5% motion blur. Used in deep unfolding online LR generation.
    """
    w = np.asarray(weights, dtype=np.float32)
    w = w / (w.sum() + 1e-8)
    choice = int(np.random.choice(3, p=w))

    if choice == 0:
        sigma = float(np.random.uniform(*iso_sigma_range))
        kernel = gen_isotropic_gaussian(k_size, sigma)
    elif choice == 1:
        sx = float(np.random.uniform(*aniso_sigma_range))
        sy = float(np.random.uniform(*aniso_sigma_range))
        theta = float(np.random.uniform(0.0, 180.0))
        kernel = gen_anisotropic_gaussian(k_size, sx, sy, theta)
    else:
        direction = float(np.random.uniform(0.0, 180.0))
        length = float(np.random.uniform(*motion_length_range))
        kernel = gen_motion_blur(direction, k_size, length)

    return kernel / (kernel.sum() + 1e-8)
