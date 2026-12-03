from src.models.deep_unfolding import DeepUnfoldingNet
from src.models.gan import GANModel
from src.models.swinir_official import SwinIRModel
from src.models.bicubic import BicubicBaseline

_REGISTRY = {
    "deep_unfolding": DeepUnfoldingNet,
    "gan": GANModel,
    "swinir": SwinIRModel,
    "bicubic": BicubicBaseline,
}


# Instantiate a model by name ("deep_unfolding"/"gan"/"swinir"/"bicubic")
# from the model: section of a config. Returns an nn.Module with infer(lr, scale).
def build_model(name: str, model_cfg: dict):
    name = name.lower()
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {sorted(_REGISTRY.keys())}"
        )
    # Inject scale from the model_cfg if present (needed for GAN)
    return _REGISTRY[name].from_config(model_cfg)


__all__ = ["DeepUnfoldingNet", "GANModel", "SwinIRModel", "BicubicBaseline", "build_model"]
