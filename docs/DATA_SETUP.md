# docs/DATA_SETUP.md

Step-by-step instructions for downloading all required data and pre-caching
model weights **before** you SSH onto the lab machine.

---

## 1. DIV2K Dataset (Track 1, bicubic degradation, x8)

Download from the official NTIRE / DIV2K website:
https://data.vision.ee.ethz.ch/cvl/DIV2K/

Files you need (Track 1, bicubic):

| File | Contents | Destination |
|---|---|---|
| `DIV2K_train_HR.zip` | 800 HR training images | `data/DIV2K/DIV2K_train_HR/` |
| `DIV2K_valid_HR.zip` | 100 HR validation images | `data/DIV2K/DIV2K_valid_HR/` |
| `DIV2K_train_LR_bicubic_X8.zip` | 800 LR x8 training images | `data/DIV2K/DIV2K_train_LR_bicubic/X8/` |
| `DIV2K_valid_LR_bicubic_X8.zip` | 100 LR x8 validation images | `data/DIV2K/DIV2K_valid_LR_bicubic/X8/` |

Expected folder layout after extraction:

```
data/DIV2K/
├── DIV2K_train_HR/
│   ├── 0001.png
│   ├── 0002.png
│   └── ...  (0001–0800)
├── DIV2K_train_LR_bicubic/
│   └── X8/
│       ├── 0001x8.png
│       ├── 0002x8.png
│       └── ...  (0001x8–0800x8)
├── DIV2K_valid_HR/
│   ├── 0801.png
│   └── ...  (0801–0900)
└── DIV2K_valid_LR_bicubic/
    └── X8/
        ├── 0801x8.png
        └── ...  (0801x8–0900x8)
```

Verify the layout with:
```bash
python checks/check_data.py --data_root data/DIV2K
```

---

## 2. x16 LR images (Experiment C)

The x16 LR images are generated at runtime by `src/data/degradation.py:downscale_x2`
applied to the official x8 LR images. No separate download is needed.

However you may want to pre-generate them to avoid repeated computation:
```bash
# (after implementing downscale_x2)
python scripts/make_x16_lr.py --data_root data/DIV2K
```
*(You can write this helper script yourself — it loops over x8 LR and applies downscale_x2.)*

---

## 3. Pre-downloading Python model weights (run on a machine with internet)

The following packages download weights automatically on first use. On a lab
machine with no internet you must pre-download them before transferring.

### LPIPS (AlexNet weights)
```python
# On a machine with internet:
import lpips
lpips.LPIPS(net='alex')
# Weights cached in: ~/.cache/torch/hub/checkpoints/
```
Transfer `~/.cache/torch/hub/checkpoints/` to the lab machine.

### VGG19 (for GAN perceptual loss)
```python
from torchvision.models import vgg19, VGG19_Weights
vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
# Weights cached in: ~/.cache/torch/hub/checkpoints/
```
Same cache directory.

### torchmetrics
No additional downloads needed — torchmetrics uses PyTorch built-ins.

---

## 4. Required Python packages

```bash
pip install -r requirements.txt
```

Or with conda:
```bash
conda env create -f environment.yml
conda activate avai2026
```

If `pip install` is not available on the lab machine, pre-build a wheel on
a compatible machine (same Python and OS version) and copy it over:
```bash
pip wheel -r requirements.txt -w wheels/
# Transfer wheels/ to lab machine, then:
pip install --no-index --find-links=wheels/ -r requirements.txt
```

---

## 5. Verifying the full setup

Run all sanity checks:
```bash
python checks/check_data.py --data_root data/DIV2K
python checks/check_metrics.py
python checks/check_models.py
```

Expected output before TODOs are filled in:
- `check_data.py`: SKIP (data not downloaded) or PASS for directory checks,
  TODO for `__getitem__`.
- `check_metrics.py`: PASS for all metric checks, TODO for `downscale_x2`.
- `check_models.py`: WARN for all models (placeholder forward active).
