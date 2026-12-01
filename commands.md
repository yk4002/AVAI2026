# Inference and report-generation commands

Run these commands from a shell at the repository root. Paths use forward slashes
for Linux and use the default `data/`, `checkpoints/`, `results/`, `figures/`, and
`tables/` directories.

## Prepare evaluation inputs

Run these once if the corresponding LR folders do not already exist:

```bash
python scripts/prepare_x16_lr.py --data_root data
python scripts/prepare_noise_lr.py --data_root data
```

The x16 command creates the x16 LR images from the x8 images. The noise command
creates the three deterministic noisy x8 LR folders used by the noise
evaluations.

## Run inference

Each command evaluates all 100 DIV2K validation images for one method and
condition, writing per-image metrics and SR-only images under
`results/<method>/<condition>/`.

### Bicubic

```bash
python scripts/evaluate.py --config configs/bicubic_x8.yaml --condition x8
python scripts/evaluate.py --config configs/bicubic_x8.yaml --condition noise_5
python scripts/evaluate.py --config configs/bicubic_x8.yaml --condition noise_10
python scripts/evaluate.py --config configs/bicubic_x8.yaml --condition noise_25
python scripts/evaluate.py --config configs/bicubic_x16.yaml --condition x16
```

### Deep Unfolding

```bash
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint checkpoints/deep_unfolding_x8/best.pth --condition x8
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint checkpoints/deep_unfolding_x8/best.pth --condition noise_5
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint checkpoints/deep_unfolding_x8/best.pth --condition noise_10
python scripts/evaluate.py --config configs/deep_unfolding_x8.yaml --checkpoint checkpoints/deep_unfolding_x8/best.pth --condition noise_25
python scripts/evaluate.py --config configs/deep_unfolding_x16.yaml --checkpoint checkpoints/deep_unfolding_x16/best.pth --condition x16
```

### GAN

```bash
python scripts/evaluate.py --config configs/gan_x8.yaml --checkpoint checkpoints/gan_x8/latest.pth --condition x8
python scripts/evaluate.py --config configs/gan_x8.yaml --checkpoint checkpoints/gan_x8/latest.pth --condition noise_5
python scripts/evaluate.py --config configs/gan_x8.yaml --checkpoint checkpoints/gan_x8/latest.pth --condition noise_10
python scripts/evaluate.py --config configs/gan_x8.yaml --checkpoint checkpoints/gan_x8/latest.pth --condition noise_25
python scripts/evaluate.py --config configs/gan_x16.yaml --checkpoint checkpoints/gan_x16/latest.pth --condition x16
```

### Transformer (SwinIR)

```bash
python scripts/evaluate.py --config configs/swinir_x8.yaml --checkpoint checkpoints/swinir_x8/best.pth --condition x8
python scripts/evaluate.py --config configs/swinir_x8.yaml --checkpoint checkpoints/swinir_x8/best.pth --condition noise_5
python scripts/evaluate.py --config configs/swinir_x8.yaml --checkpoint checkpoints/swinir_x8/best.pth --condition noise_10
python scripts/evaluate.py --config configs/swinir_x8.yaml --checkpoint checkpoints/swinir_x8/best.pth --condition noise_25
python scripts/evaluate.py --config configs/swinir_x16.yaml --checkpoint checkpoints/swinir_x16/best.pth --condition x16
```

## Run all 20 evaluations

The runner evaluates four methods across the five configured conditions:

```bash
python scripts/run_experiments.py
```

To run only selected methods or conditions, pass the corresponding options, for
example:

```bash
python scripts/run_experiments.py --methods deep_unfolding --conditions x8 noise_5 noise_10 noise_25
```

## Generate individual report figures

Each command generates one 200-dpi PNG figure in `figures/`. Existing
complete evaluations are reused; missing evaluations required for the selected
figure are run automatically.

```bash
python make_report_assets.py --only qual_x8
python make_report_assets.py --only qual_noise
python make_report_assets.py --only qual_x16
python make_report_assets.py --only noise_curves
python make_report_assets.py --only perception_distortion
```

The perception-distortion figure uses only the four clean x8 results.

## Generate individual LaTeX tables

Each command writes one LaTeX table fragment in `tables/`. Tables that need
evaluation metrics reuse complete results or run any missing required
evaluations.

```bash
python make_report_assets.py --only hyperparams
python make_report_assets.py --only overview
python make_report_assets.py --only x8
python make_report_assets.py --only noise
python make_report_assets.py --only x16
```

## Generate groups or everything

```bash
python make_report_assets.py --only figures
python make_report_assets.py --only tables
python make_report_assets.py
```

Add `--recompute` to any report command to rerun its required evaluations.
For example:

```bash
python make_report_assets.py --only qual_x8 --recompute --device cuda
```
