# src/utils/image.py
#
# Provenance: ported from SISR/utils/image.py (student-written original).
# Changes for AVAI2026: added/improved docstrings; all functions and conventions
# are identical to SISR so that metric results are directly comparable.
#
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path


# ---------------------------------------------------------------------------
# Disk I/O
# ---------------------------------------------------------------------------

def read_image_bgr(path: "Path | str") -> np.ndarray:
    """Read an image from disk as BGR uint8 [H, W, 3] using OpenCV."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def write_image_bgr(img_bgr: np.ndarray, path: "Path | str") -> None:
    """Write a BGR uint8 [H, W, 3] image to disk, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img_bgr):
        raise RuntimeError(f"cv2.imwrite failed for: {path}")


# ---------------------------------------------------------------------------
# Tensor conversions
# ---------------------------------------------------------------------------

def bgr_to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 [H, W, 3]  →  RGB float32 [3, H, W] in [0, 1].

    Convention used throughout this project for all tensor data.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)


def tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    """RGB float32 [B, 3, H, W] or [3, H, W] in [0, 1]  →  BGR uint8 [H, W, 3]."""
    if t.dim() == 4:
        t = t.squeeze(0)
    t = t.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((t * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def bgr_to_y_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 [H, W, 3]  →  Y-channel float32 [1, H, W] in [0, 1].

    PSNR and SSIM are computed on the Y channel only (OpenCV BGR→YCrCb).
    This matches the standard SR benchmark convention.
    See docs/CONVENTIONS.md for the rationale.
    """
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) / 255.0
    return torch.from_numpy(y).unsqueeze(0)  # [1, H, W]


# ---------------------------------------------------------------------------
# Spatial utilities
# ---------------------------------------------------------------------------

def shave_border(
    a: torch.Tensor,
    b: torch.Tensor,
    shave: int,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Remove *shave* pixels from all four borders of two tensors [..., H, W].

    Applied after colour-space conversion, before PSNR/SSIM computation.
    Standard value: shave = scale factor (e.g. 8 for x8 SR).
    """
    if shave <= 0:
        return a, b
    h, w = a.shape[-2:]
    if h <= 2 * shave or w <= 2 * shave:
        raise ValueError(
            f"Image spatial size ({h}×{w}) is too small for shave={shave}"
        )
    a = a[..., shave : h - shave, shave : w - shave]
    b = b[..., shave : h - shave, shave : w - shave]
    return a, b


def mod_crop(img_bgr: np.ndarray, scale: int) -> np.ndarray:
    """Crop the bottom/right of *img_bgr* so H and W are multiples of *scale*."""
    h, w = img_bgr.shape[:2]
    return img_bgr[: h - h % scale, : w - w % scale]


def crop_centre(img: np.ndarray, H: int, W: int) -> np.ndarray:
    """Return the centre H×W crop of a numpy image [h, w, ...]."""
    h, w = img.shape[:2]
    y0 = (h - H) // 2
    x0 = (w - W) // 2
    return img[y0 : y0 + H, x0 : x0 + W]


def centre_crop_matching(
    a: np.ndarray, b: np.ndarray
) -> "tuple[np.ndarray, np.ndarray]":
    """Crop both images to min(H_a, H_b) × min(W_a, W_b) at their centres.

    Used before metric computation to handle sub-pixel size differences between
    the SR output and the HR reference.
    """
    H = min(a.shape[0], b.shape[0])
    W = min(a.shape[1], b.shape[1])
    return crop_centre(a, H, W), crop_centre(b, H, W)


# ---------------------------------------------------------------------------
# Padding / unpadding for inference on arbitrary-size images
# ---------------------------------------------------------------------------

def pad_to_multiple(
    x: torch.Tensor,
    multiple: int = 8,
    mode: str = "reflect",
) -> "tuple[torch.Tensor, tuple[int, int, int, int]]":
    """Pad [B, C, H, W] so that H and W are divisible by *multiple*.

    Required by SwinIR-style transformers where window_size=8 demands
    H%8==0 and W%8==0.

    Returns:
        padded_tensor: same dtype and device as *x*.
        padding: (left, right, top, bottom) pixel counts added.
                 Pass this to :func:`crop_back` after inference.
    """
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0, 0, 0)
    # F.pad format: (left, right, top, bottom)
    padding = (0, pad_w, 0, pad_h)
    return F.pad(x, padding, mode=mode), padding


def crop_back(
    x: torch.Tensor,
    padding: "tuple[int, int, int, int]",
) -> torch.Tensor:
    """Remove padding previously added by :func:`pad_to_multiple`."""
    _, right, _, bottom = padding
    if right > 0:
        x = x[..., :-right]
    if bottom > 0:
        x = x[..., :-bottom, :]
    return x


# ---------------------------------------------------------------------------
# VRAM-safe tiled inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_chop(
    model,
    x: torch.Tensor,
    scale: int,
    shave: int = 10,
    min_size: int = 160_000,
) -> torch.Tensor:
    """Recursively split *x* into 4 overlapping tiles and stitch the SR output.

    Prevents OOM when running full-resolution DIV2K images through large models.

    Args:
        model: callable, maps [B, C, H, W] → [B, C, H*scale, W*scale].
        x: [B, C, H, W] input.
        scale: upscaling factor.
        shave: LR-pixel overlap between adjacent tiles (prevents seam artefacts).
        min_size: H*W threshold below which the full image is processed at once.
    """
    b, c, h, w = x.size()
    if h * w <= min_size:
        return model(x)

    h_half, w_half = h // 2, w // 2
    h_size = h_half + shave
    w_size = w_half + shave

    # Four overlapping tiles
    x1 = x[:, :, :h_size, :w_size]
    x2 = x[:, :, :h_size, w - w_size :]
    x3 = x[:, :, h - h_size :, :w_size]
    x4 = x[:, :, h - h_size :, w - w_size :]

    y1 = forward_chop(model, x1, scale, shave, min_size)
    y2 = forward_chop(model, x2, scale, shave, min_size)
    y3 = forward_chop(model, x3, scale, shave, min_size)
    y4 = forward_chop(model, x4, scale, shave, min_size)

    h_sr, w_sr = h * scale, w * scale
    h_half_sr, w_half_sr = h_half * scale, w_half * scale
    h_size_sr, w_size_sr = h_size * scale, w_size * scale

    out = x.new_zeros(b, c, h_sr, w_sr)
    out[:, :, :h_half_sr, :w_half_sr] = y1[:, :, :h_half_sr, :w_half_sr]
    out[:, :, :h_half_sr, w_half_sr:] = y2[:, :, :h_half_sr, w_size_sr - (w_sr - w_half_sr) :]
    out[:, :, h_half_sr:, :w_half_sr] = y3[:, :, h_size_sr - (h_sr - h_half_sr) :, :w_half_sr]
    out[:, :, h_half_sr:, w_half_sr:] = y4[:, :, h_size_sr - (h_sr - h_half_sr) :, w_size_sr - (w_sr - w_half_sr) :]
    return out
