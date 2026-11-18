# src/losses/perceptual.py
#
# Provenance: ported from SISR/models/usrgan_utils.py:VGGPerceptual
# (student-written original). No changes.
#
# Used as the perceptual term in the GAN generator loss.
# Input must be RGB float32 in [0, 1]; ImageNet normalisation is applied internally.
#
import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights


class VGGPerceptualLoss(nn.Module):
    """VGG19 feature-space loss for perceptual similarity.

    Computes the L1 distance between VGG19 feature maps of the SR and HR images.
    The network is frozen (no gradient flows through it).

    Layer choice:
        Default layer=35 corresponds to relu5_4 in VGG19, a common choice in
        SR papers (Real-ESRGAN, ESRGAN). Shallower layers capture texture;
        deeper layers capture higher-level content.

    PRE-DOWNLOADING WEIGHTS (required on lab machine):
        python -c "from torchvision.models import vgg19, VGG19_Weights; vgg19(weights=VGG19_Weights.IMAGENET1K_V1)"
        Weights are cached in ~/.cache/torch/hub/checkpoints/. See DATA_SETUP.md.

    Args:
        layer: Last VGG19 layer to use (0-indexed into vgg19.features).
    """

    def __init__(self, layer: int = 35) -> None:
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        # Slice features up to and including *layer*
        self.features = nn.Sequential(*list(vgg.features.children())[: layer + 1])
        for p in self.features.parameters():
            p.requires_grad = False  # frozen — only used as a fixed feature extractor

        # ImageNet normalisation buffers
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract VGG features from an RGB image in [0, 1].

        Args:
            x: [B, 3, H, W] float32 in [0, 1].

        Returns:
            Feature map tensor; shape depends on the chosen layer.
        """
        return self.features((x - self.mean) / self.std)
