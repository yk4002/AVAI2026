# PROVENANCE.md
#
# Every file brought from SISR or a third-party source.
# Declare ALL of these in your report's provenance section.
#
# Column definitions:
#   New path       — file in this project
#   Source         — where it came from
#   Author         — who wrote the original
#   Licence        — original licence (if known)
#   Changes        — what you changed for this project

---

## Ported from SISR (previous student project)

The SISR project was a group project. Confirm with your university's academic
integrity policy whether porting your own code from a prior submission is permitted,
and declare it appropriately.

| New path | Source (SISR) | Author | Changes |
|---|---|---|---|
| `src/utils/image.py` | `SISR/utils/image.py` | Student-written | Improved docstrings; all logic identical |
| `src/metrics/evaluate.py` | `SISR/metrics/reference.py` | Student-written | Added convention table in docstring; logic identical |
| `src/losses/perceptual.py` | `SISR/models/usrgan_utils.py : VGGPerceptual` | Student-written | Renamed class; no logic changes |
| `src/models/gan.py : Discriminator` | `SISR/models/usrgan_utils.py : Discriminator` | Student-written | None |
| `src/data/degradation.py` (kernel generators) | `SISR/utils/degrade.py` | Student-written | Added `generator` param to `add_gaussian_noise`; added `make_identity_kernel` |
| `scripts/train.py` (structure) | `SISR/train/train_usrnet.py` + `train_usrgan.py` | Student-written | Generalised to handle all three models; added scheduler; replaced WandB with file logger |

---

## Third-party code (must be cited in report)

| New path | Source | Author | Licence | Changes |
|---|---|---|---|---|
| `src/models/deep_unfolding.py` (DataNet, ResUNet, HyPaNet, helper fns) | `SISR/models/usrnet.py` | Kai Zhang, Luc Van Gool, Radu Timofte — CVPR 2020 | MIT | Inlined basic blocks; reduced nc from [64,128,256,512] to [32,64,128,256]; n_iter 8→6; wrapped in `DeepUnfoldingNet`; added `from_config` and `infer()` |
| `src/models/deep_unfolding.py` (basic blocks: `_sequential`, `_conv`, `_ResBlock`, `_downsample_strideconv`, `_upsample_convtranspose`) | `SISR/models/basicblockusrnet.py` | Kai Zhang (same repo) | MIT | Extracted only the blocks needed; simplified to use private functions |
| `src/models/transformer.py` (WindowAttention, `_window_partition`, `_window_reverse`) | `SISR/models/swinir.py` | Ze Liu, Jingyun Liang et al. — ICCV 2021 | Apache 2.0 | Extracted class; added comments; `from_config` removed (uses SRTransformer) |

**Citation for USRNet:**
> K. Zhang, L. Van Gool, R. Timofte, "Deep Unfolding Network for Image Super-Resolution",
> CVPR 2020. Code: https://github.com/cszn/USRNet (MIT)

**Citation for SwinIR:**
> J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, R. Timofte,
> "SwinIR: Image Restoration Using Swin Transformer", ICCV 2021.
> Code: https://github.com/JingyunLiang/SwinIR (Apache 2.0)

---

## Files written from scratch for this project (no prior source)

| File | Notes |
|---|---|
| `src/utils/checkpoint.py` | New |
| `src/utils/log.py` | New |
| `src/utils/seed.py` | New |
| `src/models/deep_unfolding.py : DeepUnfoldingNet` | Wrapper class + forward() TODO — new |
| `src/models/gan.py : SRGenerator, GANModel` | Skeleton + TODOs — new |
| `src/models/transformer.py : TransformerBlock, SRTransformer` | Full skeleton — new |
| `src/data/div2k.py` | New |
| `src/data/degradation.py : downscale_x2, make_identity_kernel` | New |
| `scripts/train.py` | New (inspired by SISR structure, fully rewritten) |
| `scripts/evaluate.py` | New |
| `scripts/run_experiments.py` | New |
| `scripts/make_submission.py` | New |
| `scripts/make_figures_and_tables.py` | New |
| `checks/*.py` | New |
| All YAML configs | New |
| `docs/`, `report/` | New |
