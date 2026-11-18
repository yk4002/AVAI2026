#!/usr/bin/env python
# checks/check_models.py
#
# Sanity checks for the three SR model architectures.
# Run from the AVAI2026 project root:
#   python checks/check_models.py
#
# Each check:
#   1. Builds the model on CPU (no GPU required).
#   2. Runs forward() on a small dummy LR tensor.
#   3. Verifies the output shape matches the expected SR size.
#   4. Warns if the model is using placeholder forward logic.
#
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F


def _run(name: str, fn):
    try:
        status, detail = fn()
        print(f"[{status:<5}] {name}" + (f"  -- {detail}" if detail else ""))
    except NotImplementedError as e:
        print(f"[TODO]  {name}  -- {e}")
    except AssertionError as e:
        print(f"[FAIL]  {name}  -- assertion: {e}")
    except Exception as e:
        print(f"[FAIL]  {name}  -- {type(e).__name__}: {e}")


def _is_placeholder_bicubic(sr: torch.Tensor, lr: torch.Tensor, scale: int) -> bool:
    """Return True if sr is identical to bicubic upsample of lr (placeholder active)."""
    bic = F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)
    bic = bic.clamp(0.0, 1.0)
    sr_clamped = sr.clamp(0.0, 1.0)
    return torch.allclose(sr_clamped, bic, atol=1e-4)


# ---------------------------------------------------------------------------

def check_deep_unfolding_shape():
    from src.models.deep_unfolding import DeepUnfoldingNet
    model = DeepUnfoldingNet(n_iter=2, h_nc=8, in_nc=4, out_nc=3, nc=[8, 16, 32, 64])
    model.eval()
    # Minimal LR: 2x2 windows at x8 -> 16x16 LR, 128x128 HR
    lr = torch.rand(1, 3, 4, 4)   # tiny for speed
    with torch.no_grad():
        sr = model.infer(lr, scale=8)
    expected = (1, 3, 32, 32)
    assert sr.shape == expected, f"Expected {expected}, got {tuple(sr.shape)}"
    warn = getattr(model, "_PLACEHOLDER_FORWARD", False)
    status = "WARN" if warn else "PASS"
    detail = f"shape {tuple(sr.shape)} (ok)"
    if warn:
        detail += " | WARN: _PLACEHOLDER_FORWARD=True -- TODO(me) not yet implemented"
    return status, detail


def check_gan_discriminator_shape():
    from src.models.gan import Discriminator
    D = Discriminator()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        logits = D(x)
    assert logits.shape == (2, 1), f"Expected (2,1), got {tuple(logits.shape)}"
    return "PASS", f"D(x) shape {tuple(logits.shape)} (ok)"


def check_gan_generator_shape():
    from src.models.gan import SRGenerator
    G = SRGenerator(nf=16, nb=2, gc=8, scale=8)
    G.eval()
    lr = torch.rand(1, 3, 4, 4)
    with torch.no_grad():
        sr = G(lr)
    expected = (1, 3, 32, 32)
    assert sr.shape == expected, f"Expected {expected}, got {tuple(sr.shape)}"
    warn = getattr(G, "_PLACEHOLDER_FORWARD", False) or _is_placeholder_bicubic(sr, lr, 8)
    status = "WARN" if warn else "PASS"
    detail = f"shape {tuple(sr.shape)} (ok)"
    if warn:
        detail += " | WARN: placeholder forward detected -- TODO(me) not yet implemented"
    return status, detail


def check_gan_infer_shape():
    from src.models.gan import GANModel
    # Build with tiny dimensions so it runs fast
    model = GANModel(nf=16, nb=2, gc=8, scale=8)
    model.eval()
    lr = torch.rand(1, 3, 4, 4)
    with torch.no_grad():
        sr = model.infer(lr, scale=8)
    assert sr.shape == (1, 3, 32, 32)
    assert sr.min() >= 0.0 and sr.max() <= 1.0, "infer() output not in [0,1]"
    return "PASS", f"GANModel.infer() -> {tuple(sr.shape)} in [0,1] (ok)"


def check_transformer_shape():
    from src.models.transformer import SRTransformer
    model = SRTransformer(embed_dim=16, depths=[1, 1], num_heads=[2, 2], window_size=4, scale=8)
    model.eval()
    # LR must be divisible by window_size=4
    lr = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        sr = model.infer(lr, scale=8)
    expected = (1, 3, 64, 64)
    assert sr.shape == expected, f"Expected {expected}, got {tuple(sr.shape)}"
    warn = getattr(model, "_PLACEHOLDER_FORWARD", False) or _is_placeholder_bicubic(sr, lr, 8)
    status = "WARN" if warn else "PASS"
    detail = f"shape {tuple(sr.shape)} (ok)"
    if warn:
        detail += " | WARN: placeholder forward detected -- TODO(me) not yet implemented"
    return status, detail


def check_x16_deep_unfolding_shape():
    """x16: LR (H/16, W/16) -> SR (H, W)."""
    from src.models.deep_unfolding import DeepUnfoldingNet
    model = DeepUnfoldingNet(n_iter=2, h_nc=8, in_nc=4, out_nc=3, nc=[8, 16, 32, 64])
    model.eval()
    lr = torch.rand(1, 3, 4, 4)   # 4x4 LR -> 64x64 HR at x16
    with torch.no_grad():
        sr = model.infer(lr, scale=16)
    assert sr.shape == (1, 3, 64, 64), f"Got {tuple(sr.shape)}"
    return "PASS", f"x16 deep_unfolding: (1,3,4,4) -> {tuple(sr.shape)} (ok)"


if __name__ == "__main__":
    print("=" * 60)
    print("Model architecture checks  (CPU, tiny dummy tensors)")
    print("=" * 60)
    _run("DeepUnfoldingNet.infer() -- x8 output shape", check_deep_unfolding_shape)
    _run("DeepUnfoldingNet.infer() -- x16 output shape", check_x16_deep_unfolding_shape)
    _run("Discriminator forward shape", check_gan_discriminator_shape)
    _run("SRGenerator forward shape", check_gan_generator_shape)
    _run("GANModel.infer() -- x8 output shape", check_gan_infer_shape)
    _run("SRTransformer.infer() -- x8 output shape", check_transformer_shape)
    print("=" * 60)
    print("WARN = model runs but _PLACEHOLDER_FORWARD=True (TODO not done)")
    print("TODO = function raises NotImplementedError")
