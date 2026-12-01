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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual block: return x + Conv-ReLU-Conv(x).

        Args:
            x: [B, nf, H, W] feature map.

        Returns:
            Tensor of the same shape as *x*.
        """
        return x + self.block(x)


class _Denoiser(nn.Module):
    """Small ResNet CNN: maps HR-shaped image to HR-shaped image."""

    def __init__(self, nf: int, n_res: int) -> None:
        """
        Args:
            nf:    Number of feature channels in each residual block.
            n_res: Number of residual blocks stacked in the body.
        """
        super().__init__()
        self.head = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_ResBlock(nf) for _ in range(n_res)])
        self.tail = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise / refine an HR-shaped feature map.

        Args:
            x: [B, 3, H, W] float32.

        Returns:
            Refined tensor of the same shape, via a global residual connection.
        """
        return x + self.tail(self.body(self.head(x)))


# Main model

class DeepUnfoldingNet(nn.Module):
    """Deep Unfolding SR network (gradient descent unrolling).

    Args:
        n_iter: Number of unrolled iterations.
        nf:     Feature channels in the denoiser CNN.
        n_res:  Residual blocks in the denoiser.
        scale:  Upscaling factor (8 or 16).
    """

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

    @classmethod
    def from_config(cls, cfg: dict) -> "DeepUnfoldingNet":
        """Instantiate from the ``model:`` section of a YAML config.

        Args:
            cfg: Dict with optional keys ``n_iter``, ``nf``, ``n_res``, ``scale``.
                 Any missing key falls back to the constructor default.

        Returns:
            A new :class:`DeepUnfoldingNet` instance.
        """
        return cls(
            n_iter=cfg.get("n_iter", 5),
            nf=cfg.get("nf", 32),
            n_res=cfg.get("n_res", 4),
            scale=cfg.get("scale", 8),
        )

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        """Upscale LR image via n_iter unrolled gradient descent steps.

        Args:
            lr: [B, 3, H, W] float32 in [0, 1].

        Returns:
            SR image [B, 3, H*scale, W*scale] approximately in [0, 1].
        """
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

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        return self.forward(lr).clamp(0.0, 1.0)
