# src/models/gan.py
#
# SRGAN-based GAN for x8 / x16 super-resolution.
#

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.perceptual import VGGPerceptualLoss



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



#Res Block for the generator
class _SRResBlock(nn.Module):
    """SRGAN residual block: Conv-BN-PReLU-Conv-BN with skip connection."""

    def __init__(self, nf: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(nf, nf, 3, 1, 1),
            nn.BatchNorm2d(nf),
            nn.PReLU(),
            nn.Conv2d(nf, nf, 3, 1, 1),
            nn.BatchNorm2d(nf),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


#Generator
class SRGenerator(nn.Module):
    """SRGAN generator for x8 (or x{scale}) super-resolution.


        Input [B, 3, H_lr, W_lr] in [0, 1]
              │
        conv1           Conv2d(3 → nf, 9×9, padding=4) + PReLU
              │
        body            nb × ResidualBlock:
                            Conv(nf,nf,3,p1) → BN → PReLU → Conv(nf,nf,3,p1) → BN → + x
              │
        conv2           Conv2d(nf → nf, 3×3, padding=1) + BN
                        ← add long residual from conv1 output: x = conv2(body_out) + conv1_out
              │
        upsample_x2 ×n  One PixelShuffle step per factor of 2:
                        Conv2d(nf → nf*4, 3×3, padding=1) + PixelShuffle(2) + PReLU
                        n=3 for x8 (2³=8),  n=4 for x16 (2⁴=16)
              │
        conv3           Conv2d(nf → 3, 9×9, padding=4)
              ↓
        Output [B, 3, H_lr*scale, W_lr*scale]  approximately in [0, 1] (clamp after)


    """

    def __init__(self, nf: int = 64, nb: int = 16, scale: int = 8) -> None:
        """
        Args:
            nf:    Base number of feature channels (64 in SRGAN paper).
            nb:    Number of residual blocks (16 in SRGAN paper).
            scale: Upscaling factor (8 for Experiment A/B, 16 for Experiment C).
        """
        super().__init__()
        self._scale = scale
        self._n_upsample = {8: 3, 16: 4}[scale]

        self.conv1 = nn.Sequential(nn.Conv2d(3, nf, 9, 1, 4), nn.PReLU())
        self.body = nn.Sequential(*[_SRResBlock(nf) for _ in range(nb)])
        self.conv2 = nn.Sequential(nn.Conv2d(nf, nf, 3, 1, 1), nn.BatchNorm2d(nf))

        ups = []
        for _ in range(self._n_upsample):
            ups += [nn.Conv2d(nf, nf * 4, 3, 1, 1), nn.PixelShuffle(2), nn.PReLU()]
        self.upsample = nn.Sequential(*ups)

        self.conv3 = nn.Conv2d(nf, 3, 9, 1, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map LR → SR.

        Args:
            x: [B, 3, H_lr, W_lr] float32 in [0, 1].

        Returns:
            [B, 3, H_lr * scale, W_lr * scale] approximately in [0, 1].
        """
        feat1 = self.conv1(x)
        feat = self.conv2(self.body(feat1)) + feat1
        feat = self.upsample(feat)
        # Bound the output to [0, 1] (SRGAN uses (tanh+1)/2). This keeps fake
        # images in the same range as real HR, so the discriminator cannot
        # separate them by pixel range alone — a stronger adversarial signal.
        return (torch.tanh(self.conv3(feat)) + 1.0) / 2.0

    @torch.no_grad()
    def infer(self, lr: torch.Tensor) -> torch.Tensor:
        """Run inference, clamped to [0, 1]."""
        return self.forward(lr).clamp(0.0, 1.0)


#define g step and d step separately


class GANModel(nn.Module):
    """Encapsulates GAN generator and discriminator.

    The train loop calls discriminator_step then generator_step each iteration.
    """

    def __init__(
        self, nf: int = 64, nb: int = 16, scale: int = 8,
        loss_weights: dict = None, perceptual_layer: int = 35,
    ) -> None:
        """
        Args:
            nf:           Feature channels in the generator (default 64).
            nb:           Residual blocks in the generator (default 16).
            scale:        Upscaling factor — 8 for Experiments A/B, 16 for C.
            loss_weights: Dict with keys ``"pixel"``, ``"perceptual"``,
                          ``"adversarial"`` controlling the generator loss blend.
                          Defaults to ``{pixel: 1.0, perceptual: 0.1, adversarial: 0.005}``.
            perceptual_layer: Last VGG19 feature index for the perceptual loss.
                          35 = relu5_4 (deep, SRGAN "VGG-54", features[:36]);
                          8  = relu2_2 (shallow, SRGAN "VGG-22", features[:9]).
        """
        super().__init__()
        self.generator = SRGenerator(nf=nf, nb=nb, scale=scale)
        self.discriminator = Discriminator()

        w = loss_weights or {"pixel": 1.0, "perceptual": 0.1, "adversarial": 0.005}
        self.w_pixel = float(w["pixel"])
        self.w_perceptual = float(w["perceptual"])
        self.w_adv = float(w["adversarial"])
        self._perceptual_layer = int(perceptual_layer)

        self._pixel_loss = nn.L1Loss()
        self._bce = nn.BCEWithLogitsLoss()
        # VGGPerceptualLoss is lazy-loaded on first use to avoid downloading
        # VGG19 weights when the perceptual loss is not needed (e.g. check scripts)
        self._vgg: VGGPerceptualLoss | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "GANModel":
        """Instantiate from the ``model:`` section of a YAML config.

        Args:
            cfg: Dict with optional keys ``nf``, ``nb``, ``scale``,
                 ``loss_weights``. Missing keys fall back to constructor defaults.

        Returns:
            A new :class:`GANModel` instance.
        """
        return cls(
            nf=cfg.get("nf", 64),
            nb=cfg.get("nb", 16),
            scale=cfg.get("scale", 8),
            loss_weights=cfg.get("loss_weights"),
            perceptual_layer=cfg.get("perceptual_layer", 35),
        )

    @property
    def _get_vgg(self) -> VGGPerceptualLoss:
        """Lazy-initialise VGG on first use (avoids weight download at import time)."""
        if self._vgg is None:
            device = next(self.generator.parameters()).device
            self._vgg = VGGPerceptualLoss(layer=self._perceptual_layer).to(device)
        return self._vgg

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        """Generator forward (used internally by training loop)."""
        return self.generator(lr)

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        """Run inference from LR to SR, clamped to [0, 1]."""
        return self.generator(lr).clamp(0.0, 1.0)



    def discriminator_step(
        self, real: torch.Tensor, fake_detached: torch.Tensor
    ) -> torch.Tensor:
        """BCE loss: real→1, fake→0.

        Args:
            real:          HR image [B, 3, H, W] in [0, 1].
            fake_detached: SR image [B, 3, H, W] in [0, 1], detached from G.

        Returns:
            Scalar discriminator loss.
        """
        real_logits = self.discriminator(real)
        fake_logits = self.discriminator(fake_detached)
        return (self._bce(real_logits, torch.ones_like(real_logits)) +
                self._bce(fake_logits, torch.zeros_like(fake_logits)))



    def generator_step(
        self, sr: torch.Tensor, hr: torch.Tensor
    ) -> torch.Tensor:
        """Combined generator loss: pixel L1 + VGG perceptual + adversarial BCE.

        Args:
            sr: Super-resolved image [B, 3, H, W] in [0, 1].
            hr: Ground-truth HR image [B, 3, H, W] in [0, 1].

        Returns:
            Scalar generator loss.
        """
        l_pixel = self._pixel_loss(sr, hr)

        vgg = self._get_vgg
        l_perc = torch.mean(torch.abs(vgg(sr) - vgg(hr)))

        fake_logits = self.discriminator(sr)
        l_adv = self._bce(fake_logits, torch.ones_like(fake_logits))

        return self.w_pixel * l_pixel + self.w_perceptual * l_perc + self.w_adv * l_adv
