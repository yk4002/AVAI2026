# GAN for x8 / x16 super-resolution. The architecture and two-phase training
# (pixel pre-training then adversarial fine-tuning) are based on SRGAN (Ledig et al.,
# "Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial
# Network", CVPR 2017), with an ESRGAN-style loss blend (L1 pixel + VGG perceptual
# + adversarial).

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.perceptual import VGGPerceptualLoss



# SRGAN VGG-style discriminator: a full RGB image (SR or HR) in [0, 1] -> a single
# raw logit (higher = more likely real HR), for use with nn.BCEWithLogitsLoss.
# Strided conv blocks -> AdaptiveAvgPool -> two Linear layers -> scalar logit.
# Accepts any spatial size >= 48x48.
class Discriminator(nn.Module):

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

    # [B, 3, H, W] RGB in [0, 1] -> [B, 1] real-valued logit.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))



# SRGAN generator residual block: Conv-BN-PReLU-Conv-BN with a skip connection.
class _SRResBlock(nn.Module):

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


# SRGAN generator (SRResNet backbone). Pipeline:
#   conv1 (9x9) + PReLU -> nb residual blocks -> conv2 (3x3) + BN with a long skip
#   from conv1 -> n PixelShuffle x2 upsampling steps (n=3 for x8, n=4 for x16) ->
#   conv3 (9x9) -> (tanh+1)/2 output in [0, 1]. nf=64, nb=16 follow the SRGAN paper.
class SRGenerator(nn.Module):

    def __init__(self, nf: int = 64, nb: int = 16, scale: int = 8) -> None:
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

    # Map LR [B, 3, H, W] in [0, 1] -> SR [B, 3, H*scale, W*scale] in [0, 1].
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat1 = self.conv1(x)
        feat = self.conv2(self.body(feat1)) + feat1
        feat = self.upsample(feat)
        # Map tanh output to [0, 1] to match the HR image range.
        return (torch.tanh(self.conv3(feat)) + 1.0) / 2.0

    # Run inference, clamped to [0, 1].
    @torch.no_grad()
    def infer(self, lr: torch.Tensor) -> torch.Tensor:
        return self.forward(lr).clamp(0.0, 1.0)


# The training loop updates the generator and discriminator separately.


# Bundles the generator and discriminator. The train loop calls
# discriminator_step then generator_step each iteration.
# loss_weights blends the generator loss (pixel / perceptual / adversarial;
# default {1.0, 0.1, 0.005}). perceptual_layer is the last VGG19 feature index:
# 35 = relu5_4 (deep, "VGG-54"), 8 = relu2_2 (shallow, "VGG-22").
class GANModel(nn.Module):

    def __init__(
        self, nf: int = 64, nb: int = 16, scale: int = 8,
        loss_weights: dict = None, perceptual_layer: int = 35,
    ) -> None:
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
        # Load VGG on first use to avoid downloading weights when they are not needed.
        self._vgg: VGGPerceptualLoss | None = None

    # Instantiate from the model: section of a YAML config (missing keys use defaults).
    @classmethod
    def from_config(cls, cfg: dict) -> "GANModel":
        return cls(
            nf=cfg.get("nf", 64),
            nb=cfg.get("nb", 16),
            scale=cfg.get("scale", 8),
            loss_weights=cfg.get("loss_weights"),
            perceptual_layer=cfg.get("perceptual_layer", 35),
        )

    # Lazy-initialise VGG on first use (avoids weight download at import time).
    @property
    def _get_vgg(self) -> VGGPerceptualLoss:
        if self._vgg is None:
            device = next(self.generator.parameters()).device
            self._vgg = VGGPerceptualLoss(layer=self._perceptual_layer).to(device)
        return self._vgg

    # Generator forward (used internally by the training loop).
    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        return self.generator(lr)

    # Run inference from LR to SR, clamped to [0, 1].
    @torch.no_grad()
    def infer(self, lr: torch.Tensor, scale: int) -> torch.Tensor:
        return self.generator(lr).clamp(0.0, 1.0)



    # Discriminator BCE loss (real->1, fake->0). fake_detached is the SR image
    # detached from G. Returns a scalar loss.
    def discriminator_step(
        self, real: torch.Tensor, fake_detached: torch.Tensor
    ) -> torch.Tensor:
        real_logits = self.discriminator(real)
        fake_logits = self.discriminator(fake_detached)
        return (self._bce(real_logits, torch.ones_like(real_logits)) +
                self._bce(fake_logits, torch.zeros_like(fake_logits)))



    # Combined generator loss: weighted pixel L1 + VGG perceptual + adversarial BCE
    # (sr, hr are [B, 3, H, W] in [0, 1]). Returns a scalar loss.
    def generator_step(
        self, sr: torch.Tensor, hr: torch.Tensor
    ) -> torch.Tensor:
        l_pixel = self._pixel_loss(sr, hr)

        vgg = self._get_vgg
        l_perc = torch.mean(torch.abs(vgg(sr) - vgg(hr)))

        fake_logits = self.discriminator(sr)
        l_adv = self._bce(fake_logits, torch.ones_like(fake_logits))

        return self.w_pixel * l_pixel + self.w_perceptual * l_perc + self.w_adv * l_adv
