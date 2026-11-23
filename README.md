# AVAI2026
COMSM0160 Advanced Visual AI — Single-Image Super-Resolution Coursework

DIV2K Track 1 bicubic ×8. Three methods: deep unfolding, GAN, transformer.

---

## Project structure

```
AVAI2026/
├── configs/          YAML configs for each model and scale
├── src/
│   ├── data/         DIV2K dataset class and degradation utilities
│   ├── models/       deep_unfolding.py  |  gan.py  |  transformer.py
│   ├── losses/       VGG perceptual loss
│   ├── metrics/      PSNR, SSIM, LPIPS (Y-channel / AlexNet conventions)
│   └── utils/        image I/O, checkpointing, logging, seeding
├── scripts/
│   ├── train.py                  training entry point (all three models)
│   ├── evaluate.py               evaluate one model on one condition
│   ├── run_experiments.py        sweep all methods × conditions → summary CSV
│   ├── make_figures_and_tables.py
│   └── prepare_x16_lr.py         generate x16 LR images from x8 (run once)
├── docs/
│   ├── CONVENTIONS.md            metric and data conventions (cite in report)
│   └── DATA_SETUP.md             data download and weight pre-caching
├── report/OUTLINE.md             report writing prompts

```

---

## Setup

```bash
cd AVAI2026
pip install -r requirements.txt
# or:  conda env create -f environment.yml && conda activate avai2026
```

If `pip install` is not available on the lab machine, pre-build wheels on a compatible machine and copy them over:
```bash
# Transfer wheels/ to lab machine, then:
pip install --no-index --find-links=wheels/ -r requirements.txt
```

---

## Data setup

### 1. DIV2K dataset (Track 1, bicubic x8)

Download from [data.vision.ee.ethz.ch/cvl/DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/). Files needed:

| File | Contents | Destination |
|---|---|---|
| `DIV2K_train_HR.zip` | 800 HR training images | `data/DIV2K/DIV2K_train_HR/` |
| `DIV2K_valid_HR.zip` | 100 HR validation images | `data/DIV2K/DIV2K_valid_HR/` |
| `DIV2K_train_LR_bicubic_X8.zip` | 800 LR x8 training images | `data/DIV2K/DIV2K_train_LR_bicubic/X8/` |
| `DIV2K_valid_LR_bicubic_X8.zip` | 100 LR x8 validation images | `data/DIV2K/DIV2K_valid_LR_bicubic/X8/` |

### 2. Pre-cache model weights (do this before the lab machine, which has no internet)

```python
# LPIPS (AlexNet)
import lpips; lpips.LPIPS(net='alex')

# VGG19 (GAN perceptual loss)
from torchvision.models import vgg19, VGG19_Weights
vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
```

Both cache to `~/.cache/torch/hub/checkpoints/` — transfer that directory to the lab machine.

---

## SSH into lab machine

```bash
ssh USERNAME@rd-mvb-linuxlab.bristol.ac.uk
```

---

## Data layout

After downloading DIV2K (see **Data setup** above), place it at:

```
AVAI2026/
└── data/
    └── DIV2K/
        ├── DIV2K_train_HR/              0001.png … 0800.png
        ├── DIV2K_train_LR_bicubic/X8/   0001x8.png … 0800x8.png
        ├── DIV2K_valid_HR/              0801.png … 0900.png
        └── DIV2K_valid_LR_bicubic/X8/  0801x8.png … 0900x8.png
```

---

## Running experiments

### 0. Prepare x16 LR images (once, before any x16 training)

```bash
python scripts/prepare_x16_lr.py --data_root data/DIV2K
```

Writes `DIV2K_train_LR_bicubic/X16/` and `DIV2K_valid_LR_bicubic/X16/` from the x8 images.

---

### 1. Train models (run from project root, e.g. in tmux over SSH)

Use `--name` to label the run. Everything for that run is saved to `runs/<name>/`.

```bash
# Experiments A/B — x8 models
python scripts/train.py --config configs/deep_unfolding_x8.yaml --name run1
python scripts/train.py --config configs/gan_x8.yaml             --name run1
python scripts/train.py --config configs/transformer_x8.yaml     --name run1

# Experiment C — x16 models
python scripts/train.py --config configs/deep_unfolding_x16.yaml --name run1
python scripts/train.py --config configs/gan_x16.yaml            --name run1
python scripts/train.py --config configs/transformer_x16.yaml    --name run1
```

**Resume after interruption:**
```bash
python scripts/train.py --config configs/gan_x8.yaml --name run1 --resume runs/gan/run1/latest.pth
```

Each run folder `runs/<model>/<name>/` contains:
- `best.pth` / `latest.pth` — model checkpoints
- `train_log.csv` — per-iteration loss and validation metrics
- `config.yaml` — copy of the config used
- `loss_plot.png` — train/val loss + PSNR curve, generated at end of training

---

### 2. Evaluate a single model

```bash
python scripts/evaluate.py \
    --config configs/gan_x8.yaml \
    --checkpoint runs/gan/run1/best.pth \
    --condition baseline_x8
```

Outputs go to `results/<model>/<condition>/` automatically. Override the base with `--results_dir`.

**`--condition` options:**

| Value | Description |
|---|---|
| `baseline_x8` | Clean LR bicubic ×8 (Experiment A) |
| `noise_10` | LR + Gaussian noise σ=10/255 (Experiment B) |
| `noise_25` | LR + Gaussian noise σ=25/255 (Experiment B) |
| `noise_50` | LR + Gaussian noise σ=50/255 (Experiment B) |
| `x16` | x8 LR further downscaled ×2 → x16 (Experiment C) |

Writes:
- `<output_dir>/results.csv` — per-image PSNR, SSIM, LPIPS
- `<output_dir>/images/` — LR | SR | HR strip for all 100 validation images

---

### 3. Run all experiments (sweep all methods × conditions)

```bash
python scripts/run_experiments.py \
    --results_dir results/ \
    --checkpoints_dir checkpoints/ \
    --data_root data/DIV2K
```

**Optional flags:**
```bash
--methods deep_unfolding gan transformer   # subset of methods (default: all three)
--conditions baseline_x8 noise_25 x16      # subset of conditions (default: all five)
```

Writes:
- `results/summary.csv` — mean PSNR/SSIM/LPIPS per (method, condition)
- `results/<method>/<condition>/results.csv` — per-image metrics
- `results/<method>/<condition>/images/` — LR | SR | HR comparison strips

---

### 4. Generate figures and tables

```bash
python scripts/make_figures_and_tables.py
```

**Full options:**
```bash
python scripts/make_figures_and_tables.py \
    --results_dir results \
    --log_dir logs \
    --out_dir figures \
    --methods deep_unfolding gan transformer \
    --skip_qualitative
```

Writes to `figures/` (created if absent):

| File | Contents |
|---|---|
| `4_1_comparison.png` | Bar chart: PSNR/SSIM/LPIPS for all methods (Exp A) |
| `4_1_training_curves.png` | Train loss + val loss + val PSNR over epochs |
| `4_1_gan_losses.png` | Generator and discriminator loss curves (GAN only) |
| `4_2_noise.png` | Metric vs noise level line plots (Exp B) |
| `4_3_downscaling.png` | Grouped x8 vs x16 bar charts (Exp C) |
| `qualitative_<cond>.png` | LR \| SR \| HR grids, one per condition |
| `results_table.tex` | LaTeX quantitative results table |

---

## Metric conventions
- **PSNR / SSIM**: Y-channel only, `data_range=1.0`, shave = scale pixels.
- **LPIPS**: RGB in [-1,1], AlexNet backbone. Lower = better.

---
