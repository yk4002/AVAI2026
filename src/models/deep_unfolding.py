# src/models/deep_unfolding.py
#
# Deep Unfolding SR network (USRNet-style).
#
# BUILDING BLOCKS (DataNet, ResUNet, HyPaNet and helpers):
#   Ported from SISR/models/usrnet.py and SISR/models/basicblockusrnet.py.
#   Original code by Kai Zhang, Luc Van Gool, Radu Timofte — CVPR 2020.
#   "Deep Unfolding Network for Image Super-Resolution"
#   https://github.com/cszn/USRNet  (MIT licence)
#   Changes for AVAI2026: inlined only the building blocks needed here;
#   reduced default nc from [64,128,256,512] to [32,64,128,256]; n_iter from 8 to 6.
#   See PROVENANCE.md for the full attribution.
#
# DeepUnfoldingNet.forward() — TODO(me): implement the unrolled iteration loop.
#
from __future__ import annotations

from collections import OrderedDict
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.degradation import make_identity_kernel


# =============================================================================
# Basic building blocks (from basicblockusrnet.py)
# =============================================================================

def _sequential(*args) -> nn.Sequential:
    """Flatten arbitrarily nested nn.Sequentials into one flat nn.Sequential."""
    if len(args) == 1 and not isinstance(args[0], OrderedDict):
        return args[0]
    modules = []
    for m in args:
        if isinstance(m, nn.Sequential):
            modules.extend(m.children())
        elif isinstance(m, nn.Module):
            modules.append(m)
    return nn.Sequential(*modules)


def _conv(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    bias: bool = True,
    mode: str = "CBR",
) -> nn.Sequential:
    """Build a layer sequence from a mode string.

    Mode characters:
        C = Conv2d, B = BatchNorm2d, R = ReLU, T = ConvTranspose2d
    """
    layers: List[nn.Module] = []
    for t in mode:
        if t == "C":
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=bias))
        elif t == "T":
            layers.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size, stride, padding, bias=bias))
        elif t == "B":
            layers.append(nn.BatchNorm2d(out_ch, momentum=0.9, eps=1e-4))
        elif t == "R":
            layers.append(nn.ReLU(inplace=True))
        else:
            raise NotImplementedError(f"Unknown mode character: {t}")
    return _sequential(*layers)


class _ResBlock(nn.Module):
    """Standard residual block: x + Conv-ReLU-Conv(x)."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.res = _conv(channels, channels, 3, 1, 1, bias=False, mode="CRC")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.res(x)


def _downsample_strideconv(in_ch: int, out_ch: int, mode: str = "R") -> nn.Sequential:
    """2× spatial downsampling via strided convolution."""
    return _conv(in_ch, out_ch, 2, 2, 0, bias=False, mode="C" + mode)


def _upsample_convtranspose(in_ch: int, out_ch: int, mode: str = "R") -> nn.Sequential:
    """2× spatial upsampling via transposed convolution."""
    return _conv(in_ch, out_ch, 2, 2, 0, bias=False, mode="T" + mode)


# =============================================================================
# FFT helper functions (from usrnet.py)
# =============================================================================

def _splits(a: torch.Tensor, sf: int) -> torch.Tensor:
    """Split tensor [N, C, H, W] into sf×sf blocks → [N, C, H/sf, W/sf, sf²]."""
    b = torch.stack(torch.chunk(a, sf, dim=2), dim=4)
    b = torch.cat(torch.chunk(b, sf, dim=3), dim=4)
    return b


def _p2o(psf: torch.Tensor, shape: tuple) -> torch.Tensor:
    """Convert a spatial PSF (blur kernel) to its OTF (frequency domain).

    Args:
        psf:   Blur kernel tensor [N, C, h, w].
        shape: Desired spatial size (H, W) of the OTF.

    Returns:
        OTF as a complex tensor of shape [N, C, H, W].
    """
    otf = torch.zeros(psf.shape[:-2] + shape, dtype=psf.dtype, device=psf.device)
    otf[..., : psf.shape[2], : psf.shape[3]].copy_(psf)
    # Circularly shift the kernel to the top-left corner
    for axis, axis_size in enumerate(psf.shape[2:]):
        otf = torch.roll(otf, -int(axis_size / 2), dims=axis + 2)
    return torch.fft.fftn(otf, dim=(-2, -1))


def _upsample_zeros(x: torch.Tensor, sf: int) -> torch.Tensor:
    """Zero-insertion upsampling: insert (sf-1) zeros between each pixel.

    Equivalent to the 'S^T y' term in the USRNet data-consistency step.
    """
    z = torch.zeros(x.shape[0], x.shape[1], x.shape[2] * sf, x.shape[3] * sf).type_as(x)
    z[..., ::sf, ::sf].copy_(x)
    return z


# =============================================================================
# (1) DATA MODULE — DataNet
# Closed-form data-consistency step in the Fourier domain.
#
# Mathematical form (one iteration):
#   z_k = argmin_z  ||y - (z * k)↓||²  +  α_k ||z - x_k||²
#
# This is solved exactly in the frequency domain (Wiener filter).
# y = LR image, k = blur kernel, x_k = current HR estimate, α_k = hyper-parameter.
# =============================================================================

class DataNet(nn.Module):
    """Frequency-domain data-consistency step of USRNet."""

    def forward(
        self,
        x: torch.Tensor,
        FB: torch.Tensor,
        FBC: torch.Tensor,
        F2B: torch.Tensor,
        FBFy: torch.Tensor,
        alpha: torch.Tensor,
        sf: int,
    ) -> torch.Tensor:
        """Update the HR estimate to be consistent with the LR observation.

        Args:
            x:    Current HR estimate [N, C, H, W].
            FB:   OTF of the blur kernel, complex [N, 1, H, W].
            FBC:  Conjugate of FB.
            F2B:  |FB|², real [N, 1, H, W].
            FBFy: FBC * FFT(S^T y), complex [N, 1, H, W].
            alpha: Data-consistency weight α (scalar per batch, from HyPaNet).
            sf:   Scale factor.

        Returns:
            Updated HR estimate, same shape as *x*.
        """
        FR = FBFy + torch.fft.fftn(alpha * x, dim=(-2, -1))
        x1 = FB.mul(FR)
        FBR = torch.mean(_splits(x1, sf), dim=-1)
        invW = torch.mean(_splits(F2B, sf), dim=-1)
        invWBR = FBR.div(invW + alpha)
        FCBinvWBR = FBC * invWBR.repeat(1, 1, sf, sf)
        FX = (FR - FCBinvWBR) / alpha
        return torch.fft.ifftn(FX, dim=(-2, -1)).real


# =============================================================================
# (2) PRIOR MODULE — ResUNet
# Learned image prior: a U-Net denoiser that removes artefacts from the
# data-consistency step and enforces natural image statistics.
#
# Input: [x (3 channels) | β (1 channel)] → shape [N, 4, H, W]
# Output: [N, 3, H, W]  (cleaned HR estimate)
# =============================================================================

class ResUNet(nn.Module):
    """Residual U-Net used as the denoising prior in each unfolding iteration."""

    def __init__(
        self,
        in_nc: int = 4,
        out_nc: int = 3,
        nc: List[int] = None,
        nb: int = 1,
    ) -> None:
        """
        Args:
            in_nc:  Input channels (3 RGB + 1 beta hyper-param map = 4).
            out_nc: Output channels (3 RGB).
            nc:     Feature widths at each U-Net level, length 4.
                    Default [32, 64, 128, 256] (lighter than original [64,128,256,512]).
            nb:     Number of residual blocks per level.
        """
        super().__init__()
        if nc is None:
            nc = [32, 64, 128, 256]

        self.head = _conv(in_nc, nc[0], bias=False, mode="C")

        # Encoder
        self.down1 = _sequential(
            *[_ResBlock(nc[0]) for _ in range(nb)],
            _downsample_strideconv(nc[0], nc[1]),
        )
        self.down2 = _sequential(
            *[_ResBlock(nc[1]) for _ in range(nb)],
            _downsample_strideconv(nc[1], nc[2]),
        )
        self.down3 = _sequential(
            *[_ResBlock(nc[2]) for _ in range(nb)],
            _downsample_strideconv(nc[2], nc[3]),
        )

        # Bottleneck
        self.body = _sequential(*[_ResBlock(nc[3]) for _ in range(nb)])

        # Decoder (with skip connections)
        self.up3 = _sequential(
            _upsample_convtranspose(nc[3], nc[2]),
            *[_ResBlock(nc[2]) for _ in range(nb)],
        )
        self.up2 = _sequential(
            _upsample_convtranspose(nc[2], nc[1]),
            *[_ResBlock(nc[1]) for _ in range(nb)],
        )
        self.up1 = _sequential(
            _upsample_convtranspose(nc[1], nc[0]),
            *[_ResBlock(nc[0]) for _ in range(nb)],
        )

        self.tail = _conv(nc[0], out_nc, bias=False, mode="C")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise/refine the HR estimate.

        Args:
            x: [N, in_nc, H, W]  (H, W are the HR spatial dimensions).

        Returns:
            [N, out_nc, H, W]
        """
        # Pad to nearest multiple of 8 (3 downsampling levels → divide by 8)
        h, w = x.shape[-2:]
        pad_h = int(np.ceil(h / 8) * 8 - h)
        pad_w = int(np.ceil(w / 8) * 8 - w)
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        x1 = self.head(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        xb = self.body(x4)
        xu = self.up3(xb + x4)
        xu = self.up2(xu + x3)
        xu = self.up1(xu + x2)
        out = self.tail(xu + x1)

        # Remove padding
        return out[..., :h, :w]


# =============================================================================
# (3) HYPER-PARAMETER NETWORK — HyPaNet
# Predicts per-iteration step sizes (α_k, β_k) from (sigma, sf).
# Instead of tuning them by hand, the network learns them end-to-end.
# =============================================================================

class HyPaNet(nn.Module):
    """MLP that maps (sigma, sf) → (α_1,...,α_n, β_1,...,β_n).

    Input shape:  [N, 2, 1, 1]  — sigma and sf, spatially broadcast.
    Output shape: [N, 2*n_iter, 1, 1] — positive values enforced by Softplus.
    """

    def __init__(self, in_nc: int = 2, out_nc: int = 16, channel: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(in_nc, channel, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, out_nc, 1),
            nn.Softplus(),  # ensures all outputs are strictly positive
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x) + 1e-6  # small offset for numerical stability


# =============================================================================
# MAIN MODEL — DeepUnfoldingNet
# =============================================================================

class DeepUnfoldingNet(nn.Module):
    """Deep Unfolding SR network (simplified USRNet).

    Architecture overview:
        Each of *n_iter* iterations performs:
            1. DataNet  — data-consistency step in the Fourier domain.
            2. ResUNet  — image prior / denoiser step.
        Hyperparameters (α, β) are predicted by HyPaNet from (sigma, sf).

    Optimisation problem being solved iteratively:
        min_x  || y - (x * k)↓_sf ||²  +  λ · R(x)
        where R(x) is the implicit prior from ResUNet, y is the LR image,
        k is the blur kernel, ↓_sf is downsampling by factor sf.

    At training time: k and sigma are sampled randomly (online degradation).
    At validation time: identity kernel + sigma=0 approximates bicubic LR.
    """

    # Set to True once you have implemented forward() and verified it trains.
    _PLACEHOLDER_FORWARD = True

    def __init__(
        self,
        n_iter: int = 6,
        h_nc: int = 32,
        in_nc: int = 4,
        out_nc: int = 3,
        nc: List[int] = None,
        nb: int = 1,
        kernel_size: int = 25,
    ) -> None:
        super().__init__()
        self.n = n_iter
        self.kernel_size = kernel_size

        self.d = DataNet()
        self.p = ResUNet(in_nc=in_nc, out_nc=out_nc, nc=nc, nb=nb)
        self.h = HyPaNet(in_nc=2, out_nc=n_iter * 2, channel=h_nc)

    @classmethod
    def from_config(cls, cfg: dict) -> "DeepUnfoldingNet":
        return cls(
            n_iter=cfg.get("n_iter", 6),
            h_nc=cfg.get("h_nc", 32),
            in_nc=cfg.get("in_nc", 4),
            out_nc=cfg.get("out_nc", 3),
            nc=cfg.get("nc", [32, 64, 128, 256]),
            nb=cfg.get("nb", 1),
            kernel_size=cfg.get("kernel_size", 25),
        )

    def forward(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        sf: int,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Upscale LR image *x* using the blur kernel *k* and noise level *sigma*.

        Args:
            x:     LR image [N, 3, H, W] in [0, 1].
            k:     Blur kernel [N, 1, k_size, k_size], normalised to sum=1.
            sf:    Scale factor (8 or 16).
            sigma: Noise level [N, 1, 1, 1] in [0, 1] scale.

        Returns:
            SR image [N, 3, H*sf, W*sf], values approximately in [0, 1].

        PLACEHOLDER (active while _PLACEHOLDER_FORWARD = True):
            Returns nearest-neighbour upsampling. This lets you test the
            training plumbing before implementing the real algorithm.
            Set _PLACEHOLDER_FORWARD = False once your implementation is ready.

        TODO(me): implement the unrolled iteration loop.
        WHY: this is the core of the deep unfolding method — the mathematical
             algorithm is the main contribution you need to understand and explain.
        INPUT:  x [N,3,H,W] float32 [0,1]; k [N,1,ks,ks]; sf int; sigma [N,1,1,1]
        OUTPUT: [N, 3, H*sf, W*sf] float32 approximately [0,1]

        REF (SISR): SISR/models/usrnet.py : USRNet.forward()
        WHAT IS DIFFERENT: sf=8 (or 16) instead of sf=4; nc halved; n_iter=6 not 8.
                           The FFT operations in DataNet scale automatically with sf.

        ALGORITHM SKETCH (delete before submitting):
            # 1. Pre-compute frequency-domain terms from k and x (done once per image)
            w, h = x.shape[-2:]
            FB    = _p2o(k, (w * sf, h * sf))   # OTF of kernel, complex [N,1,H*sf,W*sf]
            FBC   = torch.conj(FB)               # conjugate
            F2B   = torch.abs(FB) ** 2           # |FB|²
            STy   = _upsample_zeros(x, sf)       # zero-insert upsample [N,3,H*sf,W*sf]
            FBFy  = FBC * torch.fft.fftn(STy, dim=(-2,-1))

            # 2. Initial estimate: nearest-neighbour upsample
            x = F.interpolate(x, scale_factor=sf, mode='nearest')

            # 3. Predict all 2*n_iter hyper-parameters at once
            sf_tensor = torch.ones_like(sigma) * sf
            ab = self.h(torch.cat([sigma, sf_tensor], dim=1))  # [N, 2*n, 1, 1]

            # 4. Unrolled iterations
            for i in range(self.n):
                # Data-consistency step: enforce x is consistent with observation y
                x = self.d(x, FB, FBC, F2B, FBFy, ab[:, i:i+1, ...], sf)

                # Prior step: denoise / refine x using the learned prior network
                beta = ab[:, i + self.n : i + self.n + 1, ...].repeat(1, 1, x.shape[2], x.shape[3])
                x_input = torch.cat([x, beta], dim=1)  # [N, 4, H*sf, W*sf]
                x = self.p(x_input)

            return x
        """
        if self._PLACEHOLDER_FORWARD:
            # Placeholder: nearest-neighbour upsample (correct output shape, wrong values)
            return F.interpolate(x, scale_factor=sf, mode="nearest")

        # TODO(me): replace the placeholder with the unrolled iterations above
        raise NotImplementedError(
            "TODO(me): implement DeepUnfoldingNet.forward() — set _PLACEHOLDER_FORWARD=False first"
        )

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        """Run inference on a single LR image using an identity kernel + sigma=0.

        The identity kernel is the best available approximation for bicubic LR:
        it tells DataNet "assume the blur kernel is a delta function" (no explicit
        blur modelling). This matches the validation approach in SISR.
        """
        B = lr.shape[0]
        k = make_identity_kernel(self.kernel_size).to(lr.device)
        k = k.unsqueeze(0).expand(B, -1, -1, -1)  # [B, 1, k_size, k_size]
        sigma = torch.zeros(B, 1, 1, 1, device=lr.device, dtype=lr.dtype)
        return self.forward(lr, k, scale, sigma).clamp(0.0, 1.0)
