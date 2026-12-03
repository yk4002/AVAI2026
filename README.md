# AVAI2026

Single-image super-resolution coursework for COMSM0160 (Advanced Visual AI).

This project compares four methods on the DIV2K dataset: a bicubic baseline,
Deep Unfolding, a GAN (SRGAN-based), and SwinIR (the transformer method). They
are evaluated on bicubic x8 upscaling, x16 upscaling, and x8 with added Gaussian
noise.

---

## Project structure

```
AVAI2026/
├── commands.md       Inference and report-generation commands
├── configs/          YAML configs for each model and scale
├── make_report_assets.py
├── report_assets/    Report-figure and LaTeX-table generation
├── scripts/
│   ├── evaluate.py
│   ├── prepare_noise_lr.py
│   ├── prepare_x16_lr.py
│   ├── run_experiments.py
│   └── train.py
├── src/
│   ├── data/         DIV2K dataset and degradation utilities
│   ├── losses/       Perceptual loss
│   ├── metrics/      PSNR, SSIM, and LPIPS
│   ├── models/       Bicubic, Deep Unfolding, GAN, and SwinIR
│   └── utils/        Image I/O, checkpointing, logging, and seeding
└── docs/
    ├── brief.md
    └── figures.md
```

---

## Setup

Use a Conda environment:

```bash
cd AVAI2026
module load anaconda  
conda create -n avai2026 python=3.10 -y #only required once
conda activate avai2026
pip install -r requirements.txt
```


---

## Data setup

### 1. DIV2K dataset (Track 1, bicubic x8)

Download from [data.vision.ee.ethz.ch/cvl/DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/). Files needed:

| File | Contents | Destination |
|---|---|---|
| `DIV2K_train_HR.zip` | 800 HR training images | `data/DIV2K_train_HR/` |
| `DIV2K_valid_HR.zip` | 100 HR validation images | `data/DIV2K_valid_HR/` |
| `DIV2K_train_LR_bicubic_X8.zip` | 800 LR x8 training images | `data/DIV2K_train_LR_x8/` |
| `DIV2K_valid_LR_bicubic_X8.zip` | 100 LR x8 validation images | `data/DIV2K_valid_LR_x8/` |

### 2. Pre-cache model weights (make sure these are installed from command line on lab machine)

```python
# LPIPS (AlexNet)
import lpips; lpips.LPIPS(net='alex')

# VGG19 (GAN perceptual loss)
from torchvision.models import vgg19, VGG19_Weights
vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
```

Both cache to `~/.cache/torch/hub/checkpoints/` — transfer that directory to the lab machine.


---

## Data layout

After downloading DIV2K (see **Data setup** above), place it at:

```
AVAI2026/
└── data/
    ├── DIV2K_train_HR/       0001.png … 0800.png
    ├── DIV2K_train_LR_x8/    0001x8.png … 0800x8.png
    ├── DIV2K_valid_HR/       0801.png … 0900.png
    └── DIV2K_valid_LR_x8/   0801x8.png … 0900x8.png
```

---

## Running experiments

### 0. Prepare x16 LR images (once, before any x16 training)

```bash
python scripts/prepare_x16_lr.py --data_root data
```

Writes `DIV2K_train_LR_x16/` and `DIV2K_valid_LR_x16/` from the x8 images.

---

### 1. Train models (run from project root, e.g. in tmux over SSH)

Use `--name` to label the run. Everything for that run is saved to
`runs/<model>/<name>/`.

```bash
# Experiments A/B — x8 models (SwinIR x8 is pretrained, not trained — see "1a. SwinIR" below)
python scripts/train.py --config configs/deep_unfolding_x8.yaml --name run1
python scripts/train.py --config configs/gan_x8.yaml             --name run1

# Experiment C — x16 models (SwinIR x16 finetunes from the pretrained x8 weights)
python scripts/train.py --config configs/deep_unfolding_x16.yaml --name run1
python scripts/train.py --config configs/gan_x16.yaml            --name run1
python scripts/train.py --config configs/swinir_x16.yaml         --name finetune_x16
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

### 1a. SwinIR (official pretrained x8, finetuned x16)

The transformer method is the official **SwinIR-M** classical model. The x8 model uses
**pretrained weights** (no training); x16 is finetuned from them.

```bash
# 1) Download the official x8 weights into checkpoints/swinir_x8/ :
#    001_classicalSR_DIV2K_s48w8_SwinIR-M_x8.pth   (SwinIR releases; trained on DIV2K)

# 2) x8 inference (Experiments A/B — no training):
python scripts/evaluate.py --config configs/swinir_x8.yaml \
  --checkpoint checkpoints/swinir_x8/001_classicalSR_DIV2K_s48w8_SwinIR-M_x8.pth \
  --condition x8

# 3) x16 finetune (Experiment C) — warm-starts from the x8 weights via the config's
#    model.init_from. Run prepare_x16_lr.py first (step 0 above).
python scripts/train.py --config configs/swinir_x16.yaml --name finetune_x16
```

For `run_experiments.py` to include SwinIR x8 / noise conditions, copy the official
weights to `checkpoints/swinir_x8/best.pth` (it's a PSNR method → uses `best.pth`).

---

### 1b. Hyperparameter tuning

Train candidate runs directly with `train.py`. Give each candidate a unique `--name`
and use the overrides below to change its settings. Each run saves its effective
configuration and training log under `runs/<model>/<name>/`.

**Direct training overrides**:
`--lr` (sets all LR keys, incl. the GAN's g/d), `--total_iters`, and
`--set KEY=VALUE` (any dotted config key; a typo errors out). Example:
```bash
python scripts/train.py --config configs/deep_unfolding_x8.yaml --name pilot_lr1e-4 --lr 1e-4 --total_iters 25000
```

**Selecting the GAN (LPIPS + visual inspection on validation data).** The GAN's
quality is perceptual, so compare validation LPIPS and inspect the saved SR
images. Evaluate `latest.pth` (the final adversarial model), not `best.pth`. Run
`evaluate.py` with `--split val` so the test set stays untouched; it prints
validation PSNR/SSIM/LPIPS and saves one SR-only PNG per image to
`results/val/<model>/<condition>/images/`:
```bash
python scripts/evaluate.py --split val \
  --config runs/gan/my_candidate/config.yaml \
  --checkpoint runs/gan/my_candidate/latest.pth --condition x8
```
Repeat for each candidate, compare validation LPIPS, and inspect the same image
indices across runs. The same `--split val` + `--condition noise_25` works for visual
noise-robustness checks. (`--split test`, the default, is for final reported
numbers only.)

---

### 2. Evaluate a single model

```bash
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint runs/deep_unfolding/run1/best.pth --condition x8
```

> **Use the run's own config when evaluating a named run.** The `--config` must
> match the architecture the checkpoint was trained with. Architecture-changing
> overrides via `--set` (e.g. `model.n_iter`) mean the base `configs/*.yaml` may no
> longer match and you'll get a state_dict shape/key mismatch. Each run saves its
> **effective** config, so point `--config` at that:
> ```bash
> python scripts/evaluate.py \
>   --config runs/deep_unfolding/my_run/config.yaml \
>   --checkpoint runs/deep_unfolding/my_run/best.pth --condition x8
> ```
> The base `configs/*.yaml` only works when the run used no architecture-changing
> overrides. (Finals trained without `--name` land in `checkpoints/<model>_<scale>/`
> and match their base config.)

For the Experiment B noise conditions, use the same evaluate command and replace
only `--condition`:

Generate the noisy validation LR folders once before evaluating:

```bash
python scripts/prepare_noise_lr.py --data_root data
```

```bash
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint runs/deep_unfolding/run1/best.pth --condition noise_5
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint runs/deep_unfolding/run1/best.pth --condition noise_10
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint runs/deep_unfolding/run1/best.pth --condition noise_25
```

Outputs go to `results/<model>/<condition>/` automatically. Override the base with `--results_dir`.

**`--condition` options:**

| Value | Description |
|---|---|
| `x8` | Clean LR bicubic ×8 (Experiment A) |
| `noise_5` | LR + Gaussian noise σ=5/255 (Experiment B) |
| `noise_10` | LR + Gaussian noise σ=10/255 (Experiment B) |
| `noise_25` | LR + Gaussian noise σ=25/255 (Experiment B) |
| `x16` | x8 LR further downscaled ×2 → x16 (Experiment C) |

Writes:
- `<output_dir>/results.csv` — per-image PSNR, SSIM, LPIPS
- `<output_dir>/results_summary.txt` — mean PSNR, SSIM, LPIPS over the split
- `<output_dir>/images/` — SR-only output PNG for each validation image

---

### 3. Run all experiments (sweep all methods × conditions)

```bash
python scripts/run_experiments.py --results_dir results/ --checkpoints_dir checkpoints/ --data_root data
```

**Optional flags:**
```bash
--methods deep_unfolding gan swinir   # subset of learned methods (default: all four methods)
--conditions x8 noise_25 x16      # subset of conditions (default: all five)
```

Writes:
- `results/summary.csv` — mean PSNR/SSIM/LPIPS per (method, condition)
- `results/<method>/<condition>/results.csv` — per-image metrics
- `results/<method>/<condition>/results_summary.txt` — mean metrics for that run
- `results/<method>/<condition>/images/` — SR-only output PNGs

---

### 4. Reproducing figures and tables

```bash
python make_report_assets.py
```

The universal report-asset script reuses complete evaluation outputs and runs any
missing evaluations. To generate all assets, first prepare the x16 and noisy LR
folders, place the required checkpoints, and ensure the test split has been evaluated
or can be evaluated from the available checkpoints.

**Options:**
```bash
python make_report_assets.py --only tables
python make_report_assets.py --only qual_x8
python make_report_assets.py --recompute --device cuda
```

`--only` accepts `all`, `tables`, `figures`, or an individual asset name:
`hyperparams`, `overview`, `x8`, `noise`, `x16`, `qual_x8`,
`qual_noise`, `qual_x16`, `noise_curves`, or `perception_distortion`.
Use `--recompute` to rerun evaluations needed by the selected assets; `--device`
accepts `auto`, `cpu`, or `cuda`.

The script writes 200-dpi PNG figures to `figures/`, and LaTeX table fragments to
`tables/`. Qualitative image IDs can be pinned in
`report_assets/config.py` under `QUAL_CONFIG`. The qual-noise figure's single
noise level is set by `QUAL_NOISE_SIGMA` in the same file (5, 10, or 25).
The tables use `booktabs`; the metric-highlight cells additionally require
`xcolor` with the `table` option.

---

## Metric conventions
- **PSNR / SSIM**: Y-channel only, `data_range=1.0`, shave = scale pixels.
- **LPIPS**: RGB in [-1,1], AlexNet backbone. Lower = better.

---

## Attribution

- **SwinIR** (`src/models/swinir_official.py`) — the architecture is copied **verbatim**
  from the official SwinIR repository ([github.com/JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR),
  pinned commit `6545850`, `models/network_swinir.py`). Layer names are kept identical so
  the official pretrained checkpoints load with `strict=True`. The only additions are
  self-contained copies of the three `timm` helpers it imports and a thin `SwinIRModel`
  subclass (`from_config`/`infer`) that adds no parameters. The x8 model uses the official
  pretrained DIV2K weights; x16 is fine-tuned from them.
- **GAN** (`src/models/gan.py`) — the architecture and two-phase training (pixel
  pre-training then adversarial fine-tuning) are based on **SRGAN** (Ledig et al.,
  "Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network",
  CVPR 2017), with an ESRGAN-style loss blend (L1 pixel + VGG perceptual + adversarial).
- **Deep Unfolding** (`src/models/deep_unfolding.py`) — our own implementation of an
  unrolled gradient-descent SR network (bicubic data-consistency step + learned CNN prior
  per iteration), in the style of Monga et al., *IEEE Signal Processing Magazine*, 2021.
- **Perceptual / metric backbones** — VGG19 (`torchvision`) for the GAN perceptual loss;
  LPIPS (AlexNet) and PSNR/SSIM (`torchmetrics`) for evaluation.

---
