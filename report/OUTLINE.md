# report/OUTLINE.md
#
# Report structure for COMSM0160 Advanced Visual AI coursework.
# This file is a prompt list — do NOT copy these headings verbatim.
# Delete this file from your submission ZIP if you don't want it in the archive.

---

## Abstract (~150 words)
- One sentence: what problem, what approach (three methods), what dataset.
- Key quantitative findings: best PSNR/SSIM/LPIPS on clean x8, and how they change
  under noise and x16.
- One sentence on the main observation (e.g. which method degrades least under noise).

---

## 1. Introduction
- Why is x8 SR hard compared to x2/x4? (aliasing, information loss grows with scale.)
- Motivation for comparing deep unfolding, GAN, and transformer on the same benchmark.
- Brief overview of the paper structure.

---

## 2. Selected Methods

### 2.1 Deep Unfolding (USRNet-style)
- State the optimisation problem: `min_x ||y - (x*k)↓||² + λ R(x)`.
- Explain unrolled iterations: DataNet (data-consistency, FFT-based Wiener filter) + ResUNet (prior/denoiser) + HyPaNet (learnt hyper-parameters).
- Describe the kernel approximation used for bicubic LR (identity kernel + sigma=0).
- Explain what changes for x16 (sf=16, same architecture).

### 2.2 GAN
- Describe the generator architecture (RRDB blocks, three ×2 upsamplers for x8).
- Describe the discriminator architecture (VGG-style, single logit).
- State the loss function: L1 pixel + VGG perceptual + adversarial (BCE or RaGAN).
  Give the weights you used and why (from configs/gan_x8.yaml).
- Explain how the GAN loss encourages perceptual quality at the expense of PSNR.

### 2.3 Transformer
- Describe patch embedding, window self-attention, MLP, and global residual.
- State embed_dim, depths, num_heads, window_size from configs/transformer_x8.yaml.
- Explain how local window attention keeps compute tractable vs global attention.
- Explain the upsampling head (PixelShuffle for x8).

---

## 3. Experimental Design

### 3.1 Dataset
- DIV2K, 800 training / 100 validation, Track 1 bicubic x8.
- Official pre-generated LR images (not re-generated) — state why (MATLAB vs OpenCV bicubic).

### 3.2 Evaluation Protocol
- **Metrics**: PSNR (Y-channel, dB, higher=better), SSIM (Y-channel, [0,1], higher=better),
  LPIPS (RGB, AlexNet, [0,∞), lower=better).
- Border shave: scale pixels on all sides.
- Refer to docs/CONVENTIONS.md for the full specification.

### 3.3 Experiment A — Baseline at x8
- Evaluate all three methods on clean DIV2K validation.
- Include bicubic baseline for reference.

### 3.4 Experiment B — Noise Degradation
- Add Gaussian noise at σ ∈ {10, 25, 50}/255 to the LR input before inference.
- No retraining — test robustness of models trained on clean LR.
- Describe how noise is applied and seeded (see docs/CONVENTIONS.md).
- Report which method degrades least and why.

### 3.5 Experiment C — Further Downscaling (x16)
- x16 LR = x8 LR downscaled ×2 by bicubic.
- HR target is the same original HR image.
- Models retrained with scale=16 (modified upsampling head — describe what changed).
- Compare all three methods at x16; note performance drop vs x8.

---

## 4. Results and Discussion

### 4.1 Quantitative Table
- Include the full table from figures/table.tex (or table.md).
- Rows: method × condition. Columns: PSNR, SSIM, LPIPS.

### 4.2 Qualitative Comparison
- Include figures/comparison_<n>.png for at least 2 validation images.
- Annotate each panel with PSNR and SSIM.
- Discuss: which method produces sharper textures? Which introduces artefacts?

### 4.3 Discussion
- Under noise: which method is most robust and why? (Deep unfolding has explicit noise
  parameter; GAN may hallucinate; transformer may generalise better.)
- At x16: how does performance degrade relative to x8? Is the ranking of methods preserved?
- Limitations: training budget, model size, hyperparameter tuning.

---

## 5. Conclusions
- One paragraph: main findings, strongest and weakest method, recommended method for the challenge task.

---

## References
Cite at minimum:
- [1] Zhang et al., "Deep Unfolding Network for Image Super-Resolution", CVPR 2020.
- [2] Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution with
      Pure Synthetic Data", ICCV 2021. (for GAN architecture motivation)
- [3] Liang et al., "SwinIR: Image Restoration Using Swin Transformer", ICCV 2021.
      (for transformer architecture — declare in provenance section)
- [4] Agustsson & Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution:
      Dataset and Study", CVPR Workshops 2017. (DIV2K dataset)
- [5] Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual
      Metric" (LPIPS), CVPR 2018.
- Any other code or papers you used.

---

## Provenance / Code Declaration
- State clearly which code is your own, which is ported from SISR (previous project),
  and which is from third-party sources.
- Reference PROVENANCE.md for the full table.
- Required by the academic integrity policy.
