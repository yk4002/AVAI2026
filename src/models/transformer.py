# src/models/transformer.py
#
# Transformer-based SR model using local window self-attention.
#
# Architecture (simplified SwinIR — no shifted windows or RSTB):
#
#   patch_embed   Conv2d(3→dim, 3×3)
#   n_blocks ×    TransformerBlock(dim, n_heads, window_size)
#                 Each block: LN → WindowAttention → LN → FFN, with residuals
#   conv_after    Conv2d(dim→dim, 3×3)  +  residual from patch_embed
#   upsample      log2(scale) × [Conv2d(dim→dim*4, 3×3) + PixelShuffle(2)]
#   conv_out      Conv2d(dim→3, 3×3)
#   global res    + bicubic_upsample(input)
#
# REF: Liang et al., "SwinIR: Image Restoration Using Swin Transformer",
#      ICCV 2021. https://github.com/JingyunLiang/SwinIR
#      (This is a simplified version: no shifted windows, smaller model.)
#
from __future__ import annotations
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.image import pad_to_multiple, crop_back


# ---------------------------------------------------------------------------
# Window helpers
# ---------------------------------------------------------------------------

def _window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    """[B, H, W, C] → [B*nW, ws, ws, C]"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)


def _window_reverse(windows: torch.Tensor, ws: int, H: int, W: int) -> torch.Tensor:
    """[B*nW, ws, ws, C] → [B, H, W, C]"""
    B = int(windows.shape[0] / (H * W / ws / ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


# ---------------------------------------------------------------------------
# Window attention
# ---------------------------------------------------------------------------

class _WindowAttention(nn.Module):
    """Multi-head self-attention within non-overlapping local windows.

    Each spatial window of size ws×ws is treated independently.
    Relative position bias is added to the attention logits.

    REF: Liu et al., "Swin Transformer", ICCV 2021.
    """

    def __init__(self, dim: int, ws: int, n_heads: int) -> None:
        super().__init__()
        self.ws = ws
        self.n_heads = n_heads
        head_dim = dim // n_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # Learnable relative position bias table
        self.rel_bias = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, n_heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

        # Pre-compute relative position index
        coords = torch.stack(
            torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")
        )
        coords_flat = coords.flatten(1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("rel_idx", rel.sum(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B*nW, ws², dim] → [B*nW, ws², dim]"""
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.n_heads, C // self.n_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rel_bias[self.rel_idx.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = (attn + bias.unsqueeze(0)).softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


# ---------------------------------------------------------------------------
# Transformer block — TODO(me)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Pre-norm transformer block with window attention and FFN.

    Structure:
        x → LN → WindowAttention → + x  →  LN → FFN → + x
    """

    _PLACEHOLDER_FORWARD = True

    def __init__(
        self,
        dim: int,
        n_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
    ) -> None:
        """
        Args:
            dim:         Token / feature channel dimension.
            n_heads:     Number of attention heads (must divide ``dim`` evenly).
            window_size: Local attention window side length in pixels.
            mlp_ratio:   FFN hidden dimension = ``dim * mlp_ratio``.
        """
        super().__init__()
        self.ws = window_size

        # TODO(me): define the layers here.
        # self.norm1 = nn.LayerNorm(dim)
        # self.attn  = _WindowAttention(dim, window_size, n_heads)
        # self.norm2 = nn.LayerNorm(dim)
        # self.ffn   = nn.Sequential(
        #     nn.Linear(dim, int(dim * mlp_ratio)),
        #     nn.GELU(),
        #     nn.Linear(int(dim * mlp_ratio), dim),
        # )

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: [B, H*W, dim] token sequence.
            H, W: spatial dimensions of the feature map.

        Returns:
            [B, H*W, dim]

        TODO(me): implement the transformer block forward pass.

        ALGORITHM:
            B, N, C = x.shape

            # --- Attention sub-block (pre-norm + residual) ---
            shortcut = x
            x = self.norm1(x)
            x = x.view(B, H, W, C)
            x = _window_partition(x, self.ws)      # [B*nW, ws, ws, C]
            x = x.view(-1, self.ws ** 2, C)
            x = self.attn(x)                       # [B*nW, ws², C]
            x = x.view(-1, self.ws, self.ws, C)
            x = _window_reverse(x, self.ws, H, W)  # [B, H, W, C]
            x = x.view(B, N, C) + shortcut

            # --- FFN sub-block (pre-norm + residual) ---
            x = x + self.ffn(self.norm2(x))
            return x
        """
        if self._PLACEHOLDER_FORWARD:
            return x
        raise NotImplementedError(
            "TODO(me): implement TransformerBlock.forward() — "
            "set _PLACEHOLDER_FORWARD = False first"
        )


# ---------------------------------------------------------------------------
# SR Transformer — TODO(me)
# ---------------------------------------------------------------------------

class SRTransformer(nn.Module):
    """Transformer-based single-image super-resolution model.

    Args:
        dim:         Feature channels (token dimension).
        n_blocks:    Number of transformer blocks.
        n_heads:     Attention heads per block.
        window_size: Local attention window size (H and W must be multiples).
        mlp_ratio:   FFN hidden dim = dim * mlp_ratio.
        scale:       Upscaling factor (8 or 16).
    """

    _PLACEHOLDER_FORWARD = True

    def __init__(
        self,
        dim: int = 60,
        n_blocks: int = 6,
        n_heads: int = 4,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        scale: int = 8,
    ) -> None:
        super().__init__()
        self._scale = scale
        self.window_size = window_size
        self._n_ups = {8: 3, 16: 4}[scale]

        # TODO(me): define layers here.
        #
        # STEP 1 — patch embedding (each pixel becomes one dim-channel token):
        #   self.patch_embed = nn.Conv2d(3, dim, 3, 1, 1)
        #
        # STEP 2 — transformer blocks:
        #   self.blocks = nn.ModuleList([
        #       TransformerBlock(dim, n_heads, window_size, mlp_ratio)
        #       for _ in range(n_blocks)
        #   ])
        #
        # STEP 3 — post-body conv (for residual connection within backbone):
        #   self.conv_after = nn.Conv2d(dim, dim, 3, 1, 1)
        #
        # STEP 4 — upsample head (self._n_ups × PixelShuffle(2) steps):
        #   ups = []
        #   for _ in range(self._n_ups):
        #       ups += [nn.Conv2d(dim, dim * 4, 3, 1, 1), nn.PixelShuffle(2), nn.ReLU(inplace=True)]
        #   self.upsample = nn.Sequential(*ups)
        #
        # STEP 5 — output conv:
        #   self.conv_out = nn.Conv2d(dim, 3, 3, 1, 1)

    @classmethod
    def from_config(cls, cfg: dict) -> "SRTransformer":
        """Instantiate from the ``model:`` section of a YAML config.

        Args:
            cfg: Dict with optional keys ``dim``, ``n_blocks``, ``n_heads``,
                 ``window_size``, ``mlp_ratio``, ``scale``.
                 Missing keys fall back to constructor defaults.

        Returns:
            A new :class:`SRTransformer` instance.
        """
        return cls(
            dim=cfg.get("dim", 60),
            n_blocks=cfg.get("n_blocks", 6),
            n_heads=cfg.get("n_heads", 4),
            window_size=cfg.get("window_size", 8),
            mlp_ratio=cfg.get("mlp_ratio", 2.0),
            scale=cfg.get("scale", 8),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map LR → SR.

        Args:
            x: [B, 3, H, W] float32 in [0, 1].
               H and W must be multiples of window_size (padding handled by infer()).

        Returns:
            [B, 3, H*scale, W*scale] approximately in [0, 1].

        TODO(me): implement the transformer forward pass.

        ALGORITHM:
            B, C, H, W = x.shape

            # Global residual baseline
            x_up = F.interpolate(x, scale_factor=self._scale,
                                 mode='bicubic', align_corners=False)

            # Patch embedding
            feat = self.patch_embed(x)                        # [B, dim, H, W]

            # Transformer body: operate on token sequences
            feat_seq = feat.flatten(2).transpose(1, 2)        # [B, H*W, dim]
            for block in self.blocks:
                feat_seq = block(feat_seq, H, W)
            feat = feat_seq.transpose(1, 2).view(B, -1, H, W) # [B, dim, H, W]

            # Residual within backbone, then upsample
            feat = self.conv_after(feat) + self.patch_embed(x)
            feat = self.upsample(feat)                         # [B, dim, H*scale, W*scale]

            # Output projection + global residual
            return self.conv_out(feat) + x_up
        """
        if self._PLACEHOLDER_FORWARD:
            return F.interpolate(
                x, scale_factor=self._scale, mode="bicubic", align_corners=False
            )
        raise NotImplementedError(
            "TODO(me): implement SRTransformer.forward() — "
            "set _PLACEHOLDER_FORWARD = False first"
        )

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        """Pads to window_size multiple before inference, then crops back."""
        lr_p, pad = pad_to_multiple(lr, self.window_size)
        sr_p = self.forward(lr_p)
        return crop_back(sr_p, tuple(p * scale for p in pad)).clamp(0.0, 1.0)
