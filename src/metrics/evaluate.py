# Reference image metrics.
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import lpips

from src.utils.image import centre_crop_matching, bgr_to_tensor, bgr_to_y_tensor, shave_border


# Compute PSNR, SSIM, and LPIPS between an SR image and its HR reference.
# Conventions (state these in the report):
#   PSNR/SSIM : Y-channel only (BGR->YCrCb, channel 0), data_range 1.0, via torchmetrics.
#               Y-channel is the SR-benchmark standard; RGB PSNR is not comparable to
#               published numbers.
#   LPIPS     : full RGB mapped to [-1, 1], AlexNet backbone (lpips, net='alex'); lower is better.
#   shave     : pixels removed from all borders before metrics (use shave = scale); applied
#               after colour conversion.
#   align     : centre_crop_matching aligns SR/HR to min(H, W) when they differ by a pixel
#               (common from sub-pixel upsampling rounding).
class ReferenceMetrics:

    def __init__(self, device: torch.device, use_lpips: bool = True) -> None:
        self.device = device
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.use_lpips = use_lpips
        if use_lpips:
            self.lpips_fn = lpips.LPIPS(net="alex").to(device)

    # Compute metrics for one (SR, HR) BGR uint8 [H, W, 3] pair. shave = pixels
    # removed from each border (use shave = scale, e.g. 8 for x8). Returns floats
    # for "psnr", "ssim", and (if enabled) "lpips".
    @torch.no_grad()
    def compute(
        self,
        sr_bgr: np.ndarray,
        hr_bgr: np.ndarray,
        shave: int = 0,
    ) -> dict:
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
