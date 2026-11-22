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
│   ├── train.py              training entry point (all three models)
│   ├── evaluate.py           evaluate one model on one condition
│   ├── run_experiments.py    sweep all methods × conditions → summary CSV
│   ├── make_figures_and_tables.py
│   └── make_submission.py    create ZIP for submission
├── checks/           sanity checks (run before training)
├── docs/
│   ├── CONVENTIONS.md        metric and data conventions (cite in report)
│   └── DATA_SETUP.md         data download and weight pre-caching
├── report/OUTLINE.md         report writing prompts
└── PROVENANCE.md             provenance table for academic integrity
```

---

## Setup

```bash
# Clone the repo (or unzip) on the lab machine, then:
cd AVAI2026
pip install -r requirements.txt
# or:  conda env create -f environment.yml && conda activate avai2026
```

See `docs/DATA_SETUP.md` for downloading DIV2K and pre-caching model weights
(LPIPS AlexNet, VGG19) **before** you lose internet access on the lab machine.

---

## Data layout

ssh USERNAME@rd-mvb-linuxlab.bristol.ac.uk

After downloading DIV2K (see `docs/DATA_SETUP.md`), place it at:

```
AVAI2026/
└── data/
    └── DIV2K/
        ├── DIV2K_train_HR/           0001.png … 0800.png
        ├── DIV2K_train_LR_bicubic/X8/  0001x8.png … 0800x8.png
        ├── DIV2K_valid_HR/           0801.png … 0900.png
        └── DIV2K_valid_LR_bicubic/X8/  0801x8.png … 0900x8.png
```

Verify:
```bash
python checks/check_data.py --data_root data/DIV2K
```

---

## Running experiments

### 1. Implement the TODOs

Fill in every `# TODO(me):` block:

| File | TODOs |
|---|---|
| `src/data/div2k.py` | `DIV2KDataset.__getitem__` |
| `src/data/degradation.py` | `downscale_x2` |
| `src/models/deep_unfolding.py` | `DeepUnfoldingNet.forward` |
| `src/models/gan.py` | `SRGenerator.forward`, `GANModel.discriminator_step`, `GANModel.generator_step` |
| `src/models/transformer.py` | `TransformerBlock.forward`, `SRTransformer.forward` |
| `scripts/evaluate.py` | `_compute_image_metrics` |
| `scripts/make_figures_and_tables.py` | `_make_comparison_figure` |

After filling each TODO, run the sanity checks:
```bash
python checks/check_models.py    # shape checks (WARN = placeholder; PASS = implemented)
python checks/check_metrics.py   # metric checks
python checks/check_data.py      # data loading checks
```

### 2. Train models (run from project root over SSH, e.g. in tmux)

```bash
# Experiment A/B — x8 models
python scripts/train.py --config configs/deep_unfolding_x8.yaml
python scripts/train.py --config configs/gan_x8.yaml
python scripts/train.py --config configs/transformer_x8.yaml

# Experiment C — x16 models (retrain with new upsampling head)
python scripts/train.py --config configs/deep_unfolding_x16.yaml
python scripts/train.py --config configs/gan_x16.yaml
python scripts/train.py --config configs/transformer_x16.yaml
```

Resume a run after interruption:
```bash
python scripts/train.py --config configs/gan_x8.yaml \
    --resume checkpoints/gan_x8/latest.pth
```

### 3. Run all experiments

```bash
python scripts/run_experiments.py \
    --results_dir results/ \
    --checkpoints_dir checkpoints/ \
    --data_root data/DIV2K
```

This sweeps all (method × condition) combinations and writes:
- `results/summary.csv` — mean PSNR/SSIM/LPIPS per (method, condition)
- `results/<method>/<condition>/results.csv` — per-image metrics
- `results/<method>/<condition>/images/` — example SR images

### 4. Generate figures and tables

```bash
python scripts/make_figures_and_tables.py \
    --results_dir results/ \
    --output_dir figures/
```

Output:
- `figures/table.tex` — LaTeX quantitative table
- `figures/table.md` — Markdown quantitative table
- `figures/*_comparison.png` — qualitative comparisons

### 5. Package for submission

```bash
python scripts/make_submission.py --out submission.zip
```

Excludes: data, checkpoints, outputs, `.git`, virtual environments.

---

## Metric conventions

See `docs/CONVENTIONS.md` for the full specification. Summary:
- **PSNR / SSIM**: Y-channel only, `data_range=1.0`, shave = scale pixels.
- **LPIPS**: RGB in [-1,1], AlexNet backbone. Lower = better.

---

## Provenance

See `PROVENANCE.md` for a full table of all ported and third-party code.
