# src/metrics/evaluate.py
#
# Provenance: ported from SISR/metrics/reference.py (student-written original).
# Changes for AVAI2026: added per-method docstrings explaining every convention
# choice so you can describe your evaluation setup accurately in the report.
# No changes to the actual computation logic.
#
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import lpips

from src.utils.image import centre_crop_matching, bgr_to_tensor, bgr_to_y_tensor, shave_border


class ReferenceMetrics:
    """Compute PSNR, SSIM, and LPIPS between an SR image and its HR reference.

    Convention summary (report exactly this in your paper's experimental section):
    ┌─────────┬────────────────────────────────────────────────────────────────┐
    │ Metric  │ Convention                                                      │
    ├─────────┼────────────────────────────────────────────────────────────────┤
    │ PSNR    │ Y-channel only (OpenCV BGR→YCrCb, channel 0).                  │
    │         │ data_range = 1.0 (tensors already in [0, 1]).                  │
    │         │ torchmetrics.PeakSignalNoiseRatio.                             │
    ├─────────┼────────────────────────────────────────────────────────────────┤
    │ SSIM    │ Y-channel only, same as PSNR.                                  │
    │         │ torchmetrics.StructuralSimilarityIndexMeasure.                 │
    ├─────────┼────────────────────────────────────────────────────────────────┤
    │ LPIPS   │ Full RGB in [−1, 1]  (tensor * 2 − 1).                         │
    │         │ AlexNet backbone:  lpips.LPIPS(net='alex').                    │
    │         │ Lower is better.                                               │
    ├─────────┼────────────────────────────────────────────────────────────────┤
    │ Shave   │ *shave* pixels removed symmetrically from all borders BEFORE   │
    │         │ metric computation. Recommended: shave = scale factor.         │
    │         │ Applied after colour-space conversion.                         │
    ├─────────┼────────────────────────────────────────────────────────────────┤
    │ Align   │ centre_crop_matching aligns SR/HR to min(H,W) if sizes differ  │
    │         │ by a pixel (common due to rounding in sub-pixel upsampling).   │
    └─────────┴────────────────────────────────────────────────────────────────┘

    WHY Y-CHANNEL for PSNR/SSIM?
        The Y channel isolates luminance from chrominance. Benchmark results in
        SR papers are almost always reported on Y-channel PSNR. Using RGB PSNR
        gives different (usually slightly higher) numbers that are not comparable
        to published results. Always state which you used in the report.

    WHY RGB for LPIPS?
        LPIPS measures perceptual similarity using deep features; colour matters.
        The AlexNet backbone is the most widely reported choice in SR papers.

    PRE-DOWNLOADING LPIPS WEIGHTS (required on lab machine with no internet):
        On a machine with internet:
            python -c "import lpips; lpips.LPIPS(net='alex')"
        This caches the weights in ~/.cache/torch/hub/checkpoints/.
        Copy that directory to the lab machine before running experiments.
        See docs/DATA_SETUP.md for the full list of files to pre-download.
    """

    def __init__(self, device: torch.device, use_lpips: bool = True) -> None:
        self.device = device
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.use_lpips = use_lpips
        if use_lpips:
            self.lpips_fn = lpips.LPIPS(net="alex").to(device)

    @torch.no_grad()
    def compute(
        self,
        sr_bgr: np.ndarray,
        hr_bgr: np.ndarray,
        shave: int = 0,
    ) -> dict:
        """Compute metrics for one (SR, HR) image pair.

        Args:
            sr_bgr: Super-resolved image, BGR uint8 [H, W, 3].
            hr_bgr: Ground-truth HR image, BGR uint8 [H, W, 3].
            shave:  Pixels removed from each border before evaluation.
                    Use shave = scale (e.g. 8 for x8) to match SR benchmarks.

        Returns:
            dict with float values for "psnr", "ssim", and (if enabled) "lpips".
        """
        # Align spatial sizes; SR can be off by 1 pixel due to sub-pixel rounding
        sr_bgr, hr_bgr = centre_crop_matching(sr_bgr, hr_bgr)

        # Y-channel: PSNR and SSIM
        sr_y = bgr_to_y_tensor(sr_bgr).unsqueeze(0).to(self.device)  # [1, 1, H, W]
        hr_y = bgr_to_y_tensor(hr_bgr).unsqueeze(0).to(self.device)
        sr_y, hr_y = shave_border(sr_y, hr_y, shave)

        result = {
            "psnr": float(self.psnr(sr_y, hr_y).item()),
            "ssim": float(self.ssim(sr_y, hr_y).item()),
        }

        # RGB in [-1, 1]: LPIPS
        if self.use_lpips:
            sr_rgb = bgr_to_tensor(sr_bgr).unsqueeze(0).to(self.device)  # [1, 3, H, W]
            hr_rgb = bgr_to_tensor(hr_bgr).unsqueeze(0).to(self.device)
            sr_rgb, hr_rgb = shave_border(sr_rgb, hr_rgb, shave)
            result["lpips"] = float(
                self.lpips_fn(sr_rgb * 2.0 - 1.0, hr_rgb * 2.0 - 1.0).item()
            )

        return result
