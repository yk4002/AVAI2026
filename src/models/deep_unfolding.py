# Deep-unrolled super-resolution network.
# Each stage applies bicubic data consistency followed by a learned CNN prior.
# Based on Monga et al., IEEE Signal Processing Magazine, 2021.
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# Denoiser CNN

class _ResBlock(nn.Module):
    def __init__(self, nf: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(nf, nf, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1),
        )

    # Residual block: return x + Conv-ReLU-Conv(x), same shape as x.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


# Small ResNet CNN prior (nf channels, n_res blocks) mapping an HR-shaped
# image to an HR-shaped image.
class _Denoiser(nn.Module):

    def __init__(self, nf: int, n_res: int) -> None:
        super().__init__()
        self.head = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_ResBlock(nf) for _ in range(n_res)])
        self.tail = nn.Conv2d(nf, 3, 3, 1, 1)

    # Denoise/refine an HR-shaped [B, 3, H, W] map via a global residual connection.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.tail(self.body(self.head(x)))


# Main model

# Deep Unfolding SR network: unrolled gradient-descent steps, each a bicubic
# data-consistency update followed by a learned CNN prior. n_iter unrolled stages,
# nf/n_res size the denoiser, scale is the upscaling factor (8 or 16).
class DeepUnfoldingNet(nn.Module):

    def __init__(
        self,
        n_iter: int = 5,
        nf: int = 32,
        n_res: int = 4,
        scale: int = 8,
    ) -> None:
        super().__init__()
        self._scale = scale
        self.n_iter = n_iter

        # One learnable step size per iteration (α_k)
        self.alphas = nn.Parameter(torch.ones(n_iter) * 0.1)

        # Each unrolled stage has its own learned prior.
        self.denoisers = nn.ModuleList([_Denoiser(nf, n_res) for _ in range(n_iter)])

    # Instantiate from the model: section of a YAML config (missing keys use defaults).
    @classmethod
    def from_config(cls, cfg: dict) -> "DeepUnfoldingNet":
        return cls(
            n_iter=cfg.get("n_iter", 5),
            nf=cfg.get("nf", 32),
            n_res=cfg.get("n_res", 4),
            scale=cfg.get("scale", 8),
        )

    # Upscale LR [B, 3, H, W] in [0, 1] -> SR [B, 3, H*scale, W*scale] via n_iter
    # unrolled steps: each does a bicubic gradient (data-consistency) update with a
    # learned step size, then applies that stage's denoiser prior.
    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(lr, scale_factor=self._scale, mode="bicubic", align_corners=False)

        for k in range(self.n_iter):
            x_down = F.interpolate(x, scale_factor=1 / self._scale,
                                   mode="bicubic", align_corners=False)
            grad = F.interpolate(x_down - lr, scale_factor=self._scale,
                                 mode="bicubic", align_corners=False)
            alpha = torch.sigmoid(self.alphas[k])
            x = x - alpha * grad
            x = self.denoisers[k](x)

        return x

    # Run inference, clamped to [0, 1].
    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        return self.forward(lr).clamp(0.0, 1.0)
