# src/models/transformer.py
#
# SwinIR-based SR model with RSTB and shifted-window self-attention.
# REF: Liang et al., "SwinIR: Image Restoration Using Swin Transformer", ICCV 2021.

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.image import pad_to_multiple, crop_back


# ---------------------------------------------------------------------------
# Stochastic depth (DropPath)
# ---------------------------------------------------------------------------

def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Per-sample drop of the residual branch (stochastic depth)."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # broadcast over all but batch
    mask = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    mask.floor_()
    return x.div(keep_prob) * mask


class DropPath(nn.Module):
    """Stochastic depth: randomly zeroes a residual branch per sample in training.

    REF: Huang et al., "Deep Networks with Stochastic Depth", ECCV 2016;
    used throughout SwinIR with a linearly increasing rate across layers.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.drop_prob, self.training)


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


def _compute_attn_mask(H: int, W: int, ws: int, shift: int, device: torch.device) -> torch.Tensor:
    """SW-MSA attention mask: prevents cross-region attention after cyclic shift.

    Returns [nW, ws*ws, ws*ws] additive mask (-100 for blocked pairs, 0 otherwise).
    """
    img_mask = torch.zeros(1, H, W, 1, device=device)
    h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    cnt = 0
    for hs in h_slices:
        for ws2 in w_slices:
            img_mask[:, hs, ws2, :] = cnt
            cnt += 1
    mask_wins = _window_partition(img_mask, ws).view(-1, ws * ws)
    mask = mask_wins.unsqueeze(1) - mask_wins.unsqueeze(2)
    return mask.masked_fill(mask != 0, -100.0).masked_fill(mask == 0, 0.0)


# ---------------------------------------------------------------------------
# Window attention
# ---------------------------------------------------------------------------

class _WindowAttention(nn.Module):
    """Multi-head self-attention within non-overlapping local windows.

    Accepts an optional SW-MSA attention mask.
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

        self.rel_bias = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, n_heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """x: [B*nW, ws², dim]; mask: [nW, ws², ws²] or None."""
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.n_heads, C // self.n_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rel_bias[self.rel_idx.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.n_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.n_heads, N, N)

        attn = attn.softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B_, N, C))


# ---------------------------------------------------------------------------
# Swin Transformer Layer (W-MSA or SW-MSA)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Pre-norm transformer block with window (or shifted-window) attention and FFN."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.ws = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowAttention(dim, window_size, n_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        # Suppress shift when the feature map is only one window in either dim
        shift = self.shift_size if (H > self.ws and W > self.ws) else 0

        if shift > 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
            mask = _compute_attn_mask(H, W, self.ws, shift, x.device)
        else:
            mask = None

        x = _window_partition(x, self.ws).view(-1, self.ws ** 2, C)
        x = self.attn(x, mask=mask)
        x = _window_reverse(x.view(-1, self.ws, self.ws, C), self.ws, H, W)

        if shift > 0:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))

        x = shortcut + self.drop_path(x.view(B, N, C))
        return x + self.drop_path(self.ffn(self.norm2(x)))


# ---------------------------------------------------------------------------
# Residual Swin Transformer Block (RSTB)
# ---------------------------------------------------------------------------

class RSTB(nn.Module):
    """RSTB: depth STLs (alternating W-MSA / SW-MSA) + Conv2d + residual connection.

    REF: Liang et al., SwinIR, Figure 2.
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        n_heads: int,
        window_size: int,
        mlp_ratio: float,
        drop_paths: list | None = None,
    ) -> None:
        super().__init__()
        if drop_paths is None:
            drop_paths = [0.0] * depth
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=dim,
                n_heads=n_heads,
                window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                mlp_ratio=mlp_ratio,
                drop_path=drop_paths[i],
            )
            for i in range(depth)
        ])
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """x: [B, H*W, dim] → [B, H*W, dim]"""
        shortcut = x
        for block in self.blocks:
            x = block(x, H, W)
        B = x.shape[0]
        x = self.conv(x.transpose(1, 2).view(B, -1, H, W)).flatten(2).transpose(1, 2)
        return x + shortcut


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class SRTransformer(nn.Module):
    """SwinIR-based SR model with RSTB and shifted-window attention.

    Args:
        dim:         Feature channels (token dimension).
        n_blocks:    Number of RSTBs.
        depth:       Swin Transformer Layers per RSTB (alternates W-MSA / SW-MSA).
        n_heads:     Attention heads per block.
        window_size: Local attention window side length in pixels.
        mlp_ratio:   FFN hidden dim = dim * mlp_ratio.
        scale:       Upscaling factor (8 or 16).
        drop_path_rate: Max stochastic-depth rate; increases linearly over layers.

    Defaults match SwinIR-light (dim 60, 4 RSTBs x depth 6, 6 heads, window 8,
    mlp_ratio 2). CURRENTLY RUNNING OPTION B: literal SwinIR mean-subtraction
    normalisation. The Option A lines (bicubic global residual + zero-init head,
    starts at bicubic) are commented out in __init__ and forward for easy reversal.
    """

    def __init__(
        self,
        dim: int = 60,
        n_blocks: int = 4,
        depth: int = 6,
        n_heads: int = 6,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        scale: int = 8,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self._scale = scale
        self.window_size = window_size
        self._n_ups = {8: 3, 16: 4}[scale]

        self.patch_embed = nn.Conv2d(3, dim, 3, 1, 1)
        self.norm_embed = nn.LayerNorm(dim)  # patch_norm (SwinIR default)

        # Stochastic-depth decay rule: drop rate increases linearly across layers.
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_blocks * depth)]
        self.rstbs = nn.ModuleList([
            RSTB(
                dim=dim, depth=depth, n_heads=n_heads,
                window_size=window_size, mlp_ratio=mlp_ratio,
                drop_paths=dpr[i * depth : (i + 1) * depth],
            )
            for i in range(n_blocks)
        ])
        self.norm = nn.LayerNorm(dim)
        self.conv_after = nn.Conv2d(dim, dim, 3, 1, 1)

        # Reconstruction head (SwinIR 'pixelshuffle'): project to a dedicated
        # feature width with a LeakyReLU, upsample ×2 per step, then map to RGB.
        # conv_out is zero-init so the model starts at the bicubic baseline.
        num_feat = 64
        self.conv_before_upsample = nn.Sequential(
            nn.Conv2d(dim, num_feat, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        ups = []
        for _ in range(self._n_ups):
            ups += [nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1), nn.PixelShuffle(2)]
        self.upsample = nn.Sequential(*ups)

        self.conv_out = nn.Conv2d(num_feat, 3, 3, 1, 1)

        # === Option B (literal SwinIR normalisation) ===
        # Subtract a fixed RGB mean on input and add it back on output, in place of
        # the bicubic residual. img_range=1.0 since images are already in [0, 1].
        self.img_range = 1.0
        self.register_buffer("mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1))

        def _init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
        self.apply(_init_weights)
        # === Option A (bicubic start) — COMMENTED OUT for the Option B experiment ===
        # Zero-init the final projection so the model starts at the bicubic baseline.
        # To revert: uncomment these two lines AND restore the Option A lines in forward().
        # nn.init.zeros_(self.conv_out.weight)
        # nn.init.zeros_(self.conv_out.bias)

    @classmethod
    def from_config(cls, cfg: dict) -> "SRTransformer":
        return cls(
            dim=cfg.get("dim", 60),
            n_blocks=cfg.get("n_blocks", 4),
            depth=cfg.get("depth", 6),
            n_heads=cfg.get("n_heads", 6),
            window_size=cfg.get("window_size", 8),
            mlp_ratio=cfg.get("mlp_ratio", 2.0),
            scale=cfg.get("scale", 8),
            drop_path_rate=cfg.get("drop_path_rate", 0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # === Option A (bicubic start) — COMMENTED OUT for the Option B experiment ===
        # x_up = F.interpolate(x, scale_factor=self._scale, mode="bicubic", align_corners=False)

        # === Option B (literal SwinIR): mean-subtraction normalisation ===
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        feat_embed = self.patch_embed(x)
        feat = feat_embed.flatten(2).transpose(1, 2)
        feat = self.norm_embed(feat)  # patch_norm
        for rstb in self.rstbs:
            feat = rstb(feat, H, W)
        feat = self.norm(feat).transpose(1, 2).view(B, -1, H, W)
        feat = self.conv_after(feat) + feat_embed

        feat = self.conv_before_upsample(feat)
        feat = self.upsample(feat)
        # === Option A (bicubic start) — COMMENTED OUT; revert to this to restore ===
        # return self.conv_out(feat) + x_up
        # === Option B (literal SwinIR): de-normalise (add the mean back) ===
        return self.conv_out(feat) / self.img_range + self.mean

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        lr_p, pad = pad_to_multiple(lr, self.window_size)
        sr_p = self.forward(lr_p)
        return crop_back(sr_p, tuple(p * scale for p in pad)).clamp(0.0, 1.0)
