# src/models/gan.py
#
# Simple GAN for x8 / x16 super-resolution.
#
# Discriminator:
#   Ported from SISR/models/usrgan_utils.py : Discriminator (student-written original).
#   No changes.
#
# SRGenerator:
#   Skeleton — TODO(me) to implement the RRDB-based x8 generator.
#   See the TODO(me) docstring for step-by-step guidance.
#
# GANModel:
#   Wrapper that holds generator + discriminator.
#   discriminator_step() and generator_step() are TODO(me).
#   The train loop in scripts/train.py calls these methods — it is fully
#   implemented and shows you exactly how G and D are updated each iteration.
#
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.image import pad_to_multiple, crop_back
from src.losses.perceptual import VGGPerceptualLoss


# =============================================================================
# Discriminator — ported from SISR/models/usrgan_utils.py (student-written)
# =============================================================================

class Discriminator(nn.Module):
    """VGG-style patch discriminator.

    Takes a full RGB image (SR or HR) and outputs a single logit (un-normalised
    score). Higher = more likely to be real HR. Used in the adversarial loss.

    Architecture: 4× strided conv blocks (halving spatial dims each time)
                  → AdaptiveAvgPool → two Linear layers → scalar logit.

    Input:  [B, 3, H, W]  float32  in [0, 1]  (any spatial size ≥ 48×48).
    Output: [B, 1]  raw logit (use with nn.BCEWithLogitsLoss).
    """

    def __init__(self) -> None:
        super().__init__()

        def _block(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            _block(64, 64, stride=2),
            _block(64, 128, stride=1),
            _block(128, 128, stride=2),
            _block(128, 256, stride=1),
            _block(256, 256, stride=2),
            _block(256, 512, stride=1),
            _block(512, 512, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] RGB in [0, 1].

        Returns:
            logit: [B, 1] real-valued score.
        """
        return self.classifier(self.features(x))


# =============================================================================
# Generator — TODO(me)
# =============================================================================

class SRGenerator(nn.Module):
    """RRDB-based generator for x8 (or x{scale}) super-resolution.

    PLACEHOLDER is active until you implement forward().
    Set _PLACEHOLDER_FORWARD = False once your implementation is ready.

    Architecture hint (RRDB-based for x8):

        Input [B, 3, H_lr, W_lr] in [0, 1]
              │
        conv_in         Conv2d(3 → nf, 3×3)
              │
        body            nb × RRDB blocks (each = 3 × ResidualDenseBlock)
              │
        conv_body       Conv2d(nf → nf, 3×3)   ← long residual added here
              │
        upsample_x2 ×3  Three consecutive ×2 steps = ×8 total:
                        Each step: F.interpolate(×2, nearest) + Conv2d + LeakyReLU
              │
        conv_hr         Conv2d(nf → nf, 3×3)
              │
        conv_out        Conv2d(nf → 3, 3×3)
              ↓
        Output [B, 3, H_lr*8, W_lr*8]  approximately in [0, 1] (clamp after)

    For x16: add a FOURTH upsample_x2 step.

    REF (SISR): SISR/models/rrdbnet.py : RRDBNet and ResidualDenseBlock5C, RRDB
        Note: SISR's RRDBNet only supports scales {1,2,4}. For x8 you need three
        ×2 steps instead of two. The RRDB body is otherwise identical.

    RRDB block structure (from SISR/models/rrdbnet.py : RRDB):
        x → RDB1 → RDB2 → RDB3 → ×0.2 → + x     (outer residual)
        Each RDB (ResidualDenseBlock): 5 densely connected conv layers with
        growth channels gc. Last conv projects back to nf channels.
        Output = x + 0.2 * rdb_out                 (inner residual)

    See SISR/models/rrdbnet.py for the full implementation to reference.
    """

    _PLACEHOLDER_FORWARD = True

    def __init__(self, nf: int = 64, nb: int = 16, gc: int = 32, scale: int = 8) -> None:
        """
        Args:
            nf:    Base number of feature channels.
            nb:    Number of RRDB blocks.
            gc:    Growth channels inside each dense block.
            scale: Upscaling factor (8 for Experiment A/B, 16 for Experiment C).
        """
        super().__init__()
        self._scale = scale
        self.nf = nf
        self.nb = nb
        self.gc = gc

        # TODO(me): define layers here (conv_in, body, conv_body, upsamplers, conv_hr, conv_out)
        # Build them in __init__ so they're registered as parameters.
        # Example first layer:
        #   self.conv_in = nn.Conv2d(3, nf, 3, 1, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map LR → SR.

        Args:
            x: [B, 3, H_lr, W_lr] float32 in [0, 1].

        Returns:
            [B, 3, H_lr * scale, W_lr * scale]  approximately in [0, 1].

        TODO(me): implement the RRDB generator forward pass.
        WHY: the generator is the core of the GAN — it must learn to map LR→HR
             while satisfying both the discriminator (perceptual quality) and the
             pixel/perceptual losses (fidelity to the HR ground truth).
        INPUT:  x [B, 3, H_lr, W_lr]  float32  [0, 1]
        OUTPUT: [B, 3, H_lr*scale, W_lr*scale]  float32  approximately [0, 1]

        REF (SISR): SISR/models/rrdbnet.py : RRDBNet.forward()
        WHAT IS DIFFERENT: three ×2 upsamplers for x8 (SISR uses two for x4).
                           For x16: four ×2 upsamplers.
        """
        if self._PLACEHOLDER_FORWARD:
            # Placeholder: bicubic upsample (correct shape, no learned content)
            return F.interpolate(x, scale_factor=self._scale, mode="bicubic", align_corners=False)

        # TODO(me): replace with RRDB-based implementation
        raise NotImplementedError(
            "TODO(me): implement SRGenerator.forward() — set _PLACEHOLDER_FORWARD=False first"
        )

    @torch.no_grad()
    def infer(self, lr: torch.Tensor) -> torch.Tensor:
        """Run inference, clamped to [0, 1]."""
        return self.forward(lr).clamp(0.0, 1.0)


# =============================================================================
# GANModel — wraps generator + discriminator; exposes training steps as TODO
# =============================================================================

class GANModel(nn.Module):
    """Encapsulates the GAN generator and discriminator.

    The train loop in scripts/train.py calls:
        1. model.discriminator_step(hr, sr_detached)  — D update
        2. model.generator_step(sr, hr)               — G update

    Both are TODO(me): you implement the loss computation; the train loop
    provides the optimiser steps, gradient scaling, and logging.
    """

    _PLACEHOLDER_FORWARD = True  # mirrors SRGenerator flag for check scripts

    def __init__(
        self, nf: int = 64, nb: int = 16, gc: int = 32, scale: int = 8,
        loss_weights: dict = None,
    ) -> None:
        super().__init__()
        self.generator = SRGenerator(nf=nf, nb=nb, gc=gc, scale=scale)
        self.discriminator = Discriminator()

        w = loss_weights or {"pixel": 1.0, "perceptual": 0.1, "adversarial": 0.005}
        self.w_pixel = float(w["pixel"])
        self.w_perceptual = float(w["perceptual"])
        self.w_adv = float(w["adversarial"])

        self._pixel_loss = nn.L1Loss()
        self._bce = nn.BCEWithLogitsLoss()
        # VGGPerceptualLoss is lazy-loaded on first use to avoid downloading
        # VGG19 weights when the perceptual loss is not needed (e.g. check scripts)
        self._vgg: VGGPerceptualLoss | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "GANModel":
        return cls(
            nf=cfg.get("nf", 64),
            nb=cfg.get("nb", 16),
            gc=cfg.get("gc", 32),
            scale=cfg.get("scale", 8),
            loss_weights=cfg.get("loss_weights"),
        )

    @property
    def _get_vgg(self) -> VGGPerceptualLoss:
        """Lazy-initialise VGG on first use (avoids weight download at import time)."""
        if self._vgg is None:
            device = next(self.generator.parameters()).device
            self._vgg = VGGPerceptualLoss().to(device)
        return self._vgg

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        """Generator forward (used internally by training loop)."""
        return self.generator(lr)

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        """Run inference from LR to SR, clamped to [0, 1]."""
        return self.generator(lr).clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # Training steps — TODO(me)
    # ------------------------------------------------------------------

    def discriminator_step(
        self, real: torch.Tensor, fake_detached: torch.Tensor
    ) -> torch.Tensor:
        """Compute the discriminator loss.

        Called by the training loop AFTER generating fake_detached = G(lr).detach()
        so that gradients do NOT flow back to the generator here.

        Args:
            real:           HR image [B, 3, H, W] in [0, 1]  (real samples).
            fake_detached:  SR image [B, 3, H, W] in [0, 1]  (fake, detached).

        Returns:
            d_loss: scalar tensor.

        TODO(me): implement discriminator loss.
        WHY: the discriminator must learn to distinguish real HR from fake SR.
             Its loss signals how well it is doing; the generator uses an
             adversarial loss to fool the discriminator.
        INPUT:  real [B,3,H,W] float32 [0,1]; fake_detached same shape, no grad
        OUTPUT: scalar loss tensor

        APPROACH (standard BCE):
            real_logits = self.discriminator(real)         # [B, 1] scores for real
            fake_logits = self.discriminator(fake_detached)# [B, 1] scores for fake
            # Real should be classified as 1, fake as 0
            d_loss = (self._bce(real_logits, torch.ones_like(real_logits)) +
                      self._bce(fake_logits, torch.zeros_like(fake_logits)))
            return d_loss

        ALTERNATIVE (relativistic from SISR USRGAN, SISR/train/train_usrgan.py lines 290-307):
            real_rel = real_logits - fake_logits.mean()
            fake_rel = fake_logits - real_logits.mean()
            d_loss = (self._bce(real_rel, torch.ones_like(real_rel)) +
                      self._bce(fake_rel, torch.zeros_like(fake_rel)))
        """
        raise NotImplementedError(
            "TODO(me): implement GANModel.discriminator_step() in src/models/gan.py"
        )

    def generator_step(
        self, sr: torch.Tensor, hr: torch.Tensor
    ) -> torch.Tensor:
        """Compute the generator loss.

        Called by the training loop AFTER sr = G(lr) (with gradients).

        Args:
            sr: Super-resolved image [B, 3, H, W] in [0, 1].
            hr: Ground-truth HR image [B, 3, H, W] in [0, 1].

        Returns:
            g_loss: scalar tensor.

        TODO(me): implement generator loss.
        WHY: the generator must minimise three terms:
             (1) pixel loss    — SR should be close to HR in pixel space.
             (2) perceptual loss — SR should match HR in VGG feature space.
             (3) adversarial loss — SR should fool the discriminator.
        INPUT:  sr, hr both [B,3,H,W] float32 [0,1]
        OUTPUT: scalar loss tensor

        REF (SISR): SISR/train/train_usrgan.py lines 309-328.

        APPROACH:
            # Pixel loss (L1)
            l_pixel = self._pixel_loss(sr, hr)

            # Perceptual loss (VGG feature-space L1)
            vgg = self._get_vgg
            l_perc = torch.mean(torch.abs(vgg(sr) - vgg(hr)))

            # Adversarial loss: generator wants the discriminator to say SR is real
            fake_logits  = self.discriminator(sr)
            real_logits  = self.discriminator(hr).detach()  # stop grads through D
            # For standard BCE:
            l_adv = self._bce(fake_logits, torch.ones_like(fake_logits))
            # For relativistic (matches SISR):
            #   real_rel = real_logits - fake_logits.mean()
            #   fake_rel = fake_logits - real_logits.mean()
            #   l_adv = (self._bce(real_rel, torch.zeros_like(real_rel)) +
            #            self._bce(fake_rel, torch.ones_like(fake_rel)))

            g_loss = self.w_pixel * l_pixel + self.w_perceptual * l_perc + self.w_adv * l_adv
            return g_loss
        """
        raise NotImplementedError(
            "TODO(me): implement GANModel.generator_step() in src/models/gan.py"
        )
