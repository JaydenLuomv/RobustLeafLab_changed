# Third-party notices

This repository contains inference code and small classifier heads. It does not
bundle any third-party pretrained weights in its source tree; the large files are
declared below and are either downloaded at runtime or published separately.

## DINOv2 (Meta AI)

Models `dino-subtype`, `dino-health`, `v0.1.0` and `current` use DINOv2 ViT-S/14.
Both artefacts below are pinned by SHA-256 and downloaded at runtime into
`.model-cache/`; they are not redistributed from this repository.

| Artefact | Source | Pinned identifier |
| --- | --- | --- |
| DINOv2 source code (`dinov2-source.zip`) | https://github.com/facebookresearch/dinov2 | revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| Pretrained weights (`dinov2_vits14_pretrain.pth`) | https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/ | — |

Integrity checks performed by `robustleaflab/backbone.py` before use:

| File | SHA-256 |
| --- | --- |
| `dinov2-source.zip` | `04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48` |
| `dinov2_vits14_pretrain.pth` | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |

**Licence of the DINOv2 weights: CC BY-NC 4.0 (non-commercial).** Consequently
any deployment of `dino-subtype`, `dino-health`, `v0.1.0` or `current` that
relies on the runtime download is subject to the non-commercial restriction.
The DINOv2 source code is distributed under Apache License 2.0.

## Python dependencies

These are installed by the user and are not vendored here.

| Package | Licence |
| --- | --- |
| PyTorch, torchvision | BSD-3-Clause |
| Pillow | MIT-CMU |
| NumPy | BSD-3-Clause |

## Course data and evaluation sets

Evaluation cohorts referenced in `results/replays.json` were assembled from
publicly published plant-disease datasets (PlantVillage, PlantDoc, PlantCity,
PlantWild, Imtiaz, Rachin, Taiwan tomato, PlantSeg, Agri-Vision4) and are not
redistributed in this repository. Each cohort keeps its upstream licence in the
experiment archives; they are used here for evaluation only.
