# docs/CONVENTIONS.md

All metric and data conventions used in this project. **Report these choices
explicitly in your paper** — they determine how your numbers compare to published
results, and markers will check that you describe them correctly.

---

## Metrics

### PSNR and SSIM
| Choice | Value | Why |
|---|---|---|
| Channel | **Y-channel only** | Standard SR benchmark convention. Y (luminance) isolates structural quality from colour. RGB PSNR is typically 0.1–0.3 dB higher — not comparable to published results. |
| Colour conversion | OpenCV `BGR → YCrCb`, channel 0 | Same as SISR project. Consistent across all three models. |
| Data range | **1.0** | Tensors in [0,1]. `torchmetrics.PeakSignalNoiseRatio(data_range=1.0)`. |
| Library | `torchmetrics` | v0.11+. |
| Border shave | **scale pixels** (8 for x8, 16 for x16) | SR models are less accurate near borders. Shaving removes these before computing metrics. Standard practice in SR papers. |
| Tensor shape | [1, 1, H, W] float32 in [0,1] (Y channel) | Unsqueezed to batch dim = 1 for torchmetrics. |

### LPIPS
| Choice | Value | Why |
|---|---|---|
| Channel | **RGB** | LPIPS is a perceptual metric; colour matters. |
| Input range | **[-1, 1]** | The lpips library expects inputs in [-1,1]: `x * 2 - 1`. |
| Backbone | **AlexNet** (`lpips.LPIPS(net='alex')`) | Most widely reported in SR papers; faster than VGG. |
| Border shave | Same as PSNR/SSIM | For consistency. |
| Interpretation | **Lower is better** | Unlike PSNR/SSIM. |

---

## Data loading

| Choice | Value |
|---|---|
| Read format | OpenCV `cv2.imread(..., IMREAD_COLOR)` → BGR uint8 [H,W,3] |
| Tensor format | RGB float32 [3,H,W] in [0,1], C-first (PyTorch convention) |
| Conversion | `cv2.cvtColor(BGR, COLOR_BGR2RGB)`, divide by 255.0 |
| LR bicubic images | **Pre-downloaded official DIV2K LR images** (not re-generated). Avoids discrepancy between OpenCV bicubic and the MATLAB bicubic used to generate the official LR images. |
| Bicubic resize (when needed) | `cv2.INTER_CUBIC` matching SISR project. |
| Augmentation | Random horizontal flip (p=0.5), vertical flip (p=0.5), 4-way rotation (uniform). Same as SISR. |
| Size alignment | `mod_crop(hr, scale)` before metric computation — ensures H,W are multiples of scale. |

---

## Degradation (Experiments B and C)

### Noise (Experiment B)
| Choice | Value |
|---|---|
| Sigma definition in configs | **[0,255] scale** (e.g. `noise_sigma: 25`) |
| Sigma used internally | Divided by 255: `sigma = sigma_255 / 255.0` |
| Applied to | Float32 tensor in [0,1] after all other pre-processing |
| Clamping | Output clamped to [0,1] after adding noise |
| Seed for evaluation | `torch.Generator().manual_seed(42 + image_index)` per image for reproducibility |
| Sweep values | σ ∈ {0, 10, 25, 50} on [0,255] scale |

### Further downscale (Experiment C)
| Choice | Value |
|---|---|
| Input | Official DIV2K x8 LR images |
| Operation | ×2 bicubic downsample (`F.interpolate`, mode='bicubic') → TODO(me) to decide antialias |
| Output | x16 LR (H/16, W/16 relative to original HR) |
| HR target | **Same original HR image** (not re-generated) |
| Scale for metrics | 16 |
| Scale for model | Models must be retrained with scale=16 (new upsampling head) |

---

## Deep Unfolding — kernel at validation time

The USRNet-style model requires an explicit blur kernel at both training and
validation time. For evaluation on official DIV2K bicubic LR images:

- **Kernel**: identity (delta function at centre) — `make_identity_kernel(25)`.
- **Sigma**: 0.0.
- **Rationale**: bicubic degradation is not a Gaussian blur, so there is no
  exact kernel to pass. The identity kernel is the standard approximation used
  in the literature (also used in SISR project). This tells DataNet "assume
  the input is unblurred" — it effectively does direct prediction.

---

## Git repository

Included in submission. No data, checkpoints, or output images are committed
(see `.gitignore`). The GitHub link must appear in the report.
