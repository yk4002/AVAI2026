# COMSM0160 Advanced Visual AI: Coursework Brief (2026-2027)
# DELETE EVENTUALLY 

> **Instructions for Claude Code:** Before writing any code, read this whole file, then interview me. Ask me questions one batch at a time (max 4-5 per batch) about anything unclear or underspecified, especially the items in "Open Questions" at the bottom. Do not assume answers. Do not write the report text for me; help me with code, experiments and understanding. I must understand every algorithm I use and declare any code/text that is not my own with a citation (plagiarism software will be used).

## 1. Overview
- Summative coursework for COMSM0160 (CW version of COMSM0159). Individual work, runs 3 weeks.
- Topic: **image super-resolution (SR)**, i.e. turning a low-resolution image into a high-resolution one (from simple interpolation to learning-based methods). Used in video services, medical imaging, enhancement.
- Pick methods taught in lectures and used in labs for other inverse problems (deblurring, denoising). Bonus for a third method. A **comparative analysis** is required.
- Output: a research-paper-style report (structure in section 5), zipped with all code, plus a link to a GitHub repo.

## 2. My chosen methods
| # | Method | Category (from lectures) |
|---|--------|--------------------------|
| 1 | Deep Unfolding | Model-Based and Data-Driven ML |
| 2 | GAN | Generative AI |
| 3 | Transformer (not taught; literature-surveyed) | Challenge method |

Available lecture/lab categories, for reference:
1. Model-Based and Data-Driven ML: Deep Image Prior, Deep Unfolding
2. Generative AI: VAEs, GANs, Diffusion Models
3. Implicit Neural Representations

## 3. Dataset and metrics
- **Dataset:** NTIRE 2018 / DIV2K, **Train and Validation Track 1, bicubic x8**: https://data.vision.ee.ethz.ch/cvl/DIV2K/
- **Metrics (all required):** PSNR, SSIM, LPIPS.

## 4. Tasks and marks (40 total)
### 4.1 Comparison of Methods (15)
Pick two methods from the taught groups and compare them on DIV2K. May reuse lab code.

### 4.2 Impact of Noise Degradation (5)
- Synthetically add noise to the dataset and measure how it affects the chosen methods.
- Describe how the noise is implemented.
- Investigate several noise levels so both **low and high** noise are covered.

### 4.3 Impact of Downscaling (5)
- Take the x8-downscaled images and downscale them by a further factor of 2, then modify the methods to upscale **x16**.
- Describe how this affected performance.

### 4.4 Challenge (10)
- Run **all previous experiments** with a third method found by surveying the literature (not taught in the curriculum).
- Ideally it outperforms the other two.

### 4.5 Report (5)
Marks for overall presentation, analysis and evaluation, following the structure below.

## 5. Report structure
- **Abstract:** summary of the experiments, plus the GitHub link.
- **1. Introduction:** brief description of the SR task.
- **2. Selected Methods:** justification of the choices.
  - 2.1 Method 1: basic description with references
  - 2.2 Method 2: basic description with references
  - 2.3 Optional Method 3: basic description with references
- **3. Experimental Design:** dataset and metrics; training; validation; qualitative and quantitative comparison of methods.
- **4. Conclusions**
- **References**

## 6. Rules and submission
- Any PyTorch libraries allowed, but I must understand the algorithmic workings of the functions used.
- Code or text that is not my own must be declared in the report with a citation. Plagiarism policies and detection software apply.
- Submit one ZIP containing all source code and the report PDF named `youruserid.pdf` (replace with my actual user ID).
- No page limit; at least ~3 pages expected. The report must include the GitHub repo link.
- Submit on Blackboard: "Assessment, submission and feedback" for unit COMSM0160.
- **Deadline: 13:00, Thursday 3 December 2026.** Even one second late costs 10% per day. Submit an hour or more early.
- Support: Coursework Support Sessions, Thursdays 11:00-12:00 from week 9. TAs cannot give academic solutions.
