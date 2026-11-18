#!/usr/bin/env python
# checks/check_metrics.py
#
# Sanity checks for the metric and degradation functions.
# Run from the AVAI2026 project root:
#   python checks/check_metrics.py
#
# PASS  = check passed.
# WARN  = check ran but detected a possible issue (e.g. placeholder active).
# FAIL  = check raised an unexpected error or an assertion failed.
# TODO  = a TODO(me) is not yet implemented; not a failure, just unfinished.
#
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch


def _run(name: str, fn):
    try:
        status, detail = fn()
        tag = f"[{status}]"
        print(f"{tag:<8} {name}" + (f"  -- {detail}" if detail else ""))
    except NotImplementedError as e:
        print(f"[TODO]   {name}  -- {e}")
    except AssertionError as e:
        print(f"[FAIL]   {name}  -- assertion: {e}")
    except Exception as e:
        print(f"[FAIL]   {name}  -- {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------

def check_psnr_identity():
    from torchmetrics.image import PeakSignalNoiseRatio
    psnr = PeakSignalNoiseRatio(data_range=1.0)
    y = torch.rand(1, 1, 64, 64)
    val = psnr(y, y).item()
    assert val > 60.0 or math.isinf(val), f"PSNR(x,x) = {val:.2f}, expected inf or >60 dB"
    return "PASS", f"PSNR(x,x) = {'inf' if math.isinf(val) else f'{val:.1f} dB'}"


def check_ssim_identity():
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
    y = torch.rand(1, 1, 64, 64)
    val = ssim(y, y).item()
    assert val > 0.999, f"SSIM(x,x) = {val:.6f}, expected ~= 1.0"
    return "PASS", f"SSIM(x,x) = {val:.6f}"


def check_zero_noise():
    from src.data.degradation import add_gaussian_noise
    x = torch.rand(3, 64, 64)
    out = add_gaussian_noise(x, sigma_255=0.0)
    assert torch.allclose(x, out), "noise(x, sigma=0) changed the input"
    return "PASS", "noise(x, sigma=0) = x (ok)"


def check_noise_range():
    """Noisy output should stay in [0, 1]."""
    from src.data.degradation import add_gaussian_noise
    x = torch.rand(3, 64, 64)
    out = add_gaussian_noise(x, sigma_255=50.0)
    assert out.min() >= 0.0 and out.max() <= 1.0, (
        f"Noisy output out of range: [{out.min():.4f}, {out.max():.4f}]"
    )
    return "PASS", f"output in [{out.min():.3f}, {out.max():.3f}] (ok)"


def check_noise_reproducible():
    """Same seed -> same noise."""
    from src.data.degradation import add_gaussian_noise
    x = torch.rand(3, 64, 64)
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    out1 = add_gaussian_noise(x, 25.0, generator=g1)
    out2 = add_gaussian_noise(x, 25.0, generator=g2)
    assert torch.allclose(out1, out2), "Same seed produced different noise -- not reproducible"
    return "PASS", "same seed -> identical noise (ok)"


def check_downscale_x2():
    """downscale_x2 should halve spatial dims."""
    from src.data.degradation import downscale_x2
    x = torch.rand(1, 3, 32, 48)
    out = downscale_x2(x)
    assert out.shape == (1, 3, 16, 24), f"Expected (1,3,16,24), got {tuple(out.shape)}"
    assert out.min() >= 0.0 and out.max() <= 1.0, "downscale_x2 output out of [0,1]"
    return "PASS", f"(1,3,32,48) -> {tuple(out.shape)} (ok)"


def check_reference_metrics():
    """ReferenceMetrics should run without crashing on random arrays."""
    import numpy as np
    from src.metrics.evaluate import ReferenceMetrics
    device = torch.device("cpu")
    metrics = ReferenceMetrics(device=device, use_lpips=False)
    # Identical images
    img = (torch.rand(64, 64, 3).numpy() * 255).astype("uint8")
    result = metrics.compute(img, img, shave=4)
    assert "psnr" in result and "ssim" in result
    assert result["psnr"] > 60.0 or math.isinf(result["psnr"]), (
        f"PSNR(x,x) via ReferenceMetrics = {result['psnr']}"
    )
    return "PASS", f"PSNR={result['psnr']:.1f} SSIM={result['ssim']:.4f}"


if __name__ == "__main__":
    print("=" * 50)
    print("Metric & degradation sanity checks")
    print("=" * 50)
    _run("PSNR(x,x) is inf or >60 dB", check_psnr_identity)
    _run("SSIM(x,x) ~= 1.0", check_ssim_identity)
    _run("noise(x, sigma=0) = x (no change)", check_zero_noise)
    _run("noisy output stays in [0,1]", check_noise_range)
    _run("noise with same seed is reproducible", check_noise_reproducible)
    _run("downscale_x2 halves spatial dims", check_downscale_x2)
    _run("ReferenceMetrics.compute() runs on CPU", check_reference_metrics)
    print("=" * 50)
