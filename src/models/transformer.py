# src/models/transformer.py
#
# Transformer-based SR model — written from scratch.
#
# WindowAttention building block:
#   Ported from SISR/models/swinir.py (which is itself the official SwinIR code).
#   Original authors: Ze Liu, Jingyun Liang et al. — "SwinIR: Image Restoration
#   Using Swin Transformer" (ICCV 2021). https://github.com/JingyunLiang/SwinIR
#   Licence: Apache 2.0.  See PROVENANCE.md.
#   Provided here as a REFERENCE building block — you are free to use it, adapt
#   it, or write your own attention mechanism from scratch.
#
# TransformerBlock, SRTransformer — TODO(me): write the architecture.
#   Detailed guidance is in the class docstrings below.
#
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.image import pad_to_multiple, crop_back


# =============================================================================
# Reference building block: WindowAttention (from SwinIR)
# =============================================================================

def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition [B, H, W, C] into non-overlapping windows.

    Returns: [B * num_windows, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size, window_size, C)


def _window_reverse(
    windows: torch.Tensor, window_size: int, H: int, W: int
) -> torch.Tensor:
    """Reverse of _window_partition.

    Args:
        windows: [B * num_windows, window_size, window_size, C]

    Returns:
        [B, H, W, C]
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention with relative position bias.

    Ported from SISR/models/swinir.py : WindowAttention (SwinIR official code).
    See PROVENANCE.md for attribution.

    Local self-attention is computed within non-overlapping windows of size
    window_size × window_size. This reduces the O(N²) cost of global attention
    to O(N * window_size²), making it tractable for image restoration.

    Relative position bias: a learnable bias B[i,j] is added to the attention
    logits based on the relative position of query and key tokens within the window.
    This encodes spatial structure without absolute position embeddings.

    Args:
        dim:         Number of input channels (= embed_dim per token).
        window_size: Spatial window size (integer; default 8 to match SwinIR).
        num_heads:   Number of attention heads.
        qkv_bias:    If True, add a learnable bias to Q, K, V projections.
        attn_drop:   Dropout on attention weights.
        proj_drop:   Dropout on the output projection.
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table: (2*ws-1)² entries, one per (Δi, Δj) pair
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Pre-compute relative position index for each token pair in a window
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))  # [2, ws, ws]
        coords_flat = coords.flatten(1)  # [2, ws²]
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # [2, ws², ws²]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))  # [ws², ws²]

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x:    [num_windows * B, N, C]  where N = window_size².
            mask: Optional attention mask for shifted windows.

        Returns:
            [num_windows * B, N, C]
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Add relative position bias
        bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1).permute(2, 0, 1).contiguous()
        attn = attn + bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


# =============================================================================
# Transformer block — TODO(me)
# =============================================================================

class TransformerBlock(nn.Module):
    """One transformer block: LayerNorm → WindowAttention → LayerNorm → MLP.

    This is the fundamental repeating unit of the transformer backbone.
    Guidance:

    STANDARD TRANSFORMER BLOCK STRUCTURE:
        x  ──┬──> LayerNorm ──> WindowAttention ──> + ──> LayerNorm ──> MLP ──> + ──>  x_out
             └────────────────────────────────────┘       └───────────────────────┘
              (residual connection 1)                       (residual connection 2)

    MLP:
        Linear(embed_dim → embed_dim * mlp_ratio)
        GELU activation
        Linear(embed_dim * mlp_ratio → embed_dim)
        Dropout

    PRE-NORM (above) vs POST-NORM:
        SwinIR uses pre-norm (LayerNorm before the attention/MLP).
        Pre-norm is empirically more stable for deep transformers.

    SHIFTED WINDOW ATTENTION (optional):
        SwinIR alternates between regular windows and windows shifted by
        (window_size//2, window_size//2) to allow cross-window information flow.
        This is optional for a simplified version; regular windows work fine.

    REF (SISR): SISR/models/swinir.py : SwinTransformerBlock (full SwinIR block).
    """

    _PLACEHOLDER_FORWARD = True

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        attn_drop: float = 0.0,
        drop: float = 0.0,
    ) -> None:
        """
        Args:
            dim:         Number of channels (= embed_dim).
            num_heads:   Number of attention heads.
            window_size: Local attention window size.
            mlp_ratio:   MLP hidden dim = dim * mlp_ratio.
            attn_drop:   Dropout on attention weights.
            drop:        Dropout on MLP output.
        """
        super().__init__()
        self.window_size = window_size

        # TODO(me): define the layers here (LayerNorms, WindowAttention, MLP)
        # Example:
        #   self.norm1 = nn.LayerNorm(dim)
        #   self.attn  = WindowAttention(dim, window_size, num_heads, attn_drop=attn_drop)
        #   self.norm2 = nn.LayerNorm(dim)
        #   self.mlp   = nn.Sequential(
        #       nn.Linear(dim, int(dim * mlp_ratio)),
        #       nn.GELU(),
        #       nn.Linear(int(dim * mlp_ratio), dim),
        #       nn.Dropout(drop),
        #   )

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: [B, H*W, C]  (sequence of patch tokens)
            H: spatial height
            W: spatial width

        Returns:
            [B, H*W, C]

        TODO(me): implement the transformer block.
        WHY: this is the core building block of your transformer architecture.
        INPUT:  x [B, H*W, C]  float32
        OUTPUT: [B, H*W, C]    float32  (same shape; block is a residual unit)

        REF (SISR): SISR/models/swinir.py : SwinTransformerBlock.forward()
        WHAT IS DIFFERENT: you are free to omit shifted windows for simplicity;
            use regular non-overlapping windows only.

        ALGORITHM SKETCH:
            shortcut = x
            x = self.norm1(x)
            # Reshape to [B, H, W, C] for windowing
            x = x.view(B, H, W, C)
            # Partition into windows
            x_windows = _window_partition(x, self.window_size)        # [B*nW, ws, ws, C]
            x_windows = x_windows.view(-1, self.window_size**2, C)    # [B*nW, ws², C]
            # Apply attention within each window
            attn_windows = self.attn(x_windows)                       # [B*nW, ws², C]
            # Reverse windowing
            attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
            x = _window_reverse(attn_windows, self.window_size, H, W) # [B, H, W, C]
            x = x.view(B, H * W, C)
            # First residual
            x = shortcut + x
            # MLP + second residual
            x = x + self.mlp(self.norm2(x))
            return x
        """
        if self._PLACEHOLDER_FORWARD:
            return x  # identity pass-through for plumbing tests

        raise NotImplementedError(
            "TODO(me): implement TransformerBlock.forward() in src/models/transformer.py"
        )


# =============================================================================
# SR Transformer — TODO(me)
# =============================================================================

class SRTransformer(nn.Module):
    """Transformer-based single-image super-resolution model.

    Written from scratch. The WindowAttention building block above is provided
    as a reference — you are free to use it or write your own.

    Recommended architecture (simplified SwinIR):

        x [B, 3, H_lr, W_lr]
           │
        patch_embed   Conv2d(3 → embed_dim, 3×3, padding=1)
                      (each pixel becomes one token of dimension embed_dim)
           │
        transformer_body
                      len(depths) stages, each containing depths[i] TransformerBlocks
                      No downsampling between stages (all operate at the same resolution).
           │
        conv_after_body  Conv2d(embed_dim → embed_dim, 3×3)
                         Add the GLOBAL RESIDUAL from the input after this.
           │
        upsample_head    For x8: either one PixelShuffle(8) [one step]
                         or three consecutive PixelShuffle(2) [three steps].
                         PixelShuffle(r): Conv2d(embed_dim → embed_dim * r², 3×3)
                                         then PixelShuffle(r)
           │
        conv_out         Conv2d(embed_dim → 3, 3×3)
           ↓
        SR [B, 3, H_lr*8, W_lr*8]

    GLOBAL RESIDUAL:
        Before the transformer body, bicubic-upsample the LR input to HR size.
        After the upsampler head, add this residual to the output:
            sr = conv_out(upsample(transformer_features)) + bicubic_upsample(lr)
        This is the standard SwinIR trick: the transformer only needs to learn
        the residual correction on top of a bicubic baseline, which is easier.

    TOKEN SEQUENCE:
        The image [B, C, H, W] is flattened into a sequence [B, H*W, C] before
        passing through the transformer blocks. After each block, reshape back
        to [B, H, W, C] for windowing, then back to [B, H*W, C] for LayerNorm.

    PADDING:
        The window size (default 8) requires H and W to be multiples of 8.
        pad_to_multiple() is called in infer() automatically; you do NOT need
        to handle this inside forward().

    REF (SISR): SISR/models/swinir.py (the full SwinIR implementation).
        Your model is simpler: smaller embed_dim, fewer stages, no shifted windows.
    """

    _PLACEHOLDER_FORWARD = True

    def __init__(
        self,
        embed_dim: int = 64,
        depths: List[int] = None,
        num_heads: List[int] = None,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        scale: int = 8,
        upsampler: str = "pixelshuffle",
    ) -> None:
        """
        Args:
            embed_dim:   Channel width (number of features per token).
            depths:      List giving the number of TransformerBlocks per stage.
            num_heads:   List giving the number of attention heads per stage.
            window_size: Local attention window size; must divide the LR spatial dims.
            mlp_ratio:   MLP hidden dim multiplier.
            scale:       Upscaling factor (8 for x8, 16 for x16).
            upsampler:   "pixelshuffle" is the standard choice.
        """
        super().__init__()
        if depths is None:
            depths = [4, 4, 4, 4]
        if num_heads is None:
            num_heads = [4, 4, 4, 4]

        assert len(depths) == len(num_heads), "depths and num_heads must have the same length"

        self.embed_dim = embed_dim
        self.window_size = window_size
        self._scale = scale

        # TODO(me): define layers here.
        # Example patch embedding:
        #   self.patch_embed = nn.Conv2d(3, embed_dim, 3, 1, 1)
        # Example transformer stages:
        #   self.stages = nn.ModuleList([
        #       nn.ModuleList([TransformerBlock(embed_dim, num_heads[i], window_size, mlp_ratio)
        #                      for _ in range(depths[i])])
        #       for i in range(len(depths))
        #   ])
        # Example upsampler (3 × PixelShuffle(2) for x8):
        #   ups = []
        #   for _ in range(3):  # 2^3 = 8
        #       ups += [nn.Conv2d(embed_dim, embed_dim * 4, 3, 1, 1), nn.PixelShuffle(2), nn.ReLU()]
        #   self.upsample = nn.Sequential(*ups)

    @classmethod
    def from_config(cls, cfg: dict) -> "SRTransformer":
        return cls(
            embed_dim=cfg.get("embed_dim", 64),
            depths=cfg.get("depths", [4, 4, 4, 4]),
            num_heads=cfg.get("num_heads", [4, 4, 4, 4]),
            window_size=cfg.get("window_size", 8),
            mlp_ratio=cfg.get("mlp_ratio", 2.0),
            scale=cfg.get("scale", 8),
            upsampler=cfg.get("upsampler", "pixelshuffle"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map LR → SR.

        Args:
            x: [B, 3, H_lr, W_lr] float32 in [0, 1].
               H_lr and W_lr must be multiples of window_size (padding handled by infer()).

        Returns:
            [B, 3, H_lr * scale, W_lr * scale]  approximately in [0, 1].

        TODO(me): implement the full transformer forward pass.
        WHY: this is your original architecture contribution for the challenge task.
        INPUT:  x [B, 3, H, W]  float32  [0, 1]  with H%window_size==0, W%window_size==0
        OUTPUT: [B, 3, H*scale, W*scale]  float32  approximately [0, 1]

        REF (SISR): SISR/models/swinir.py : SwinIR.forward() — adapt and simplify.
        WHAT IS DIFFERENT: you are writing from scratch; smaller model; no shifted windows needed.

        HIGH-LEVEL SKETCH:
            B, C, H, W = x.shape

            # 1. Global residual baseline (bicubic upsample of input)
            x_up = F.interpolate(x, scale_factor=self._scale, mode='bicubic', align_corners=False)

            # 2. Patch embedding: [B,3,H,W] → [B,embed_dim,H,W]
            feat = self.patch_embed(x)

            # 3. Transformer body: flatten → transformer stages → unflatten
            feat_seq = feat.flatten(2).transpose(1, 2)   # [B, H*W, embed_dim]
            for stage in self.stages:
                for block in stage:
                    feat_seq = block(feat_seq, H, W)
            feat = feat_seq.transpose(1, 2).view(B, self.embed_dim, H, W)

            # 4. After-body conv + global residual
            feat = self.conv_after_body(feat) + self.patch_embed(x)  # residual within backbone

            # 5. Upsample head
            feat = self.upsample(feat)

            # 6. Output projection + global residual
            return self.conv_out(feat) + x_up
        """
        if self._PLACEHOLDER_FORWARD:
            # Placeholder: bicubic upsample (correct output shape, no learned content)
            return F.interpolate(x, scale_factor=self._scale, mode="bicubic", align_corners=False)

        raise NotImplementedError(
            "TODO(me): implement SRTransformer.forward() — set _PLACEHOLDER_FORWARD=False first"
        )

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        """Run inference on an arbitrary-size LR image.

        Pads *lr* to the nearest multiple of window_size before forwarding,
        then removes the padding from the SR output.
        """
        lr_padded, padding = pad_to_multiple(lr, self.window_size)
        sr_padded = self.forward(lr_padded)
        # The upsampled padding must be scaled too
        scaled_padding = tuple(p * scale for p in padding)
        sr = crop_back(sr_padded, scaled_padding)
        return sr.clamp(0.0, 1.0)
