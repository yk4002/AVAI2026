# Perceptual feature loss used by the GAN generator.
# Inputs are RGB float32 in [0, 1]; ImageNet normalization is applied internally.
import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights


# Frozen VGG19 feature-space loss for perceptual similarity: L1 distance between
# VGG19 feature maps of the SR and HR images. layer is the last (0-indexed)
# vgg19.features layer to use; 35 = relu5_4 (ESRGAN/Real-ESRGAN default), shallower
# layers capture texture, deeper layers higher-level content.
# Pre-download weights on the lab machine with:
#   python -c "from torchvision.models import vgg19, VGG19_Weights; vgg19(weights=VGG19_Weights.IMAGENET1K_V1)"
class VGGPerceptualLoss(nn.Module):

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

    # Extract VGG features from an RGB image [B, 3, H, W] in [0, 1]
    # (output shape depends on the chosen layer).
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features((x - self.mean) / self.std)
