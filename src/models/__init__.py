# src/models/__init__.py
from src.models.deep_unfolding import DeepUnfoldingNet
from src.models.gan import GANModel
from src.models.transformer import SRTransformer
from src.models.swinir_official import SwinIRModel
from src.models.bicubic import BicubicBaseline

_REGISTRY = {
    "deep_unfolding": DeepUnfoldingNet,
    "gan": GANModel,
    "transformer": SRTransformer,
    "swinir": SwinIRModel,
    "bicubic": BicubicBaseline,
}


def build_model(name: str, model_cfg: dict):
    """Instantiate a model by name from the ``model`` section of a config.

    Args:
        name:      One of ``"deep_unfolding"``, ``"gan"``, ``"transformer"``,
                   or ``"bicubic"``.
        model_cfg: The ``model:`` dict from the YAML config.

    Returns:
        An ``nn.Module`` with an ``infer(lr, scale)`` method.
    """
    name = name.lower()
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {sorted(_REGISTRY.keys())}"
        )
    # Inject scale from the model_cfg if present (needed for GAN)
    return _REGISTRY[name].from_config(model_cfg)


__all__ = ["DeepUnfoldingNet", "GANModel", "SRTransformer", "SwinIRModel", "BicubicBaseline", "build_model"]
