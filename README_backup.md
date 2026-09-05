# FedHiDiff

Federated Hierarchical Diffusion for privacy-preserving, multi-modal medical image
segmentation. Six datasets, four modalities, ~19 simulated clients, central LDM
pretraining + per-client LoRA, FedBN aggregation, asymmetric DP-SGD.

This is **Phase 0**: repo scaffold, configs, and environment verification only.
No model code runs yet — the goal is a clean, reproducible skeleton that Phase 1
(data loaders) and beyond build directly on top of.

## Phase plan (9 phases total)

0. Scaffold (this phase): folder structure, configs, dependency pinning, env checks
1. Data loaders: DRIVE + CHASE_DB1 + Kvasir-SEG + CVC-ClinicDB (reuse HiDiff-style
   loaders), BraTS 2024 GLI + Synapse (axial-only 3D→2D slicing, written from scratch)
2. Central LDM backbone: architecture + pretraining loop
3. Per-client LoRA adapters
4. Federated orchestration: client/server loop, FedBN aggregation, SCAFFOLD (non-private arm)
5. Privacy: asymmetric DP-SGD (Opacus) on backbone, empirical memorization audit on LoRA
6. CRS gating: KID (medical-pretrained feature space) + PyRadiomics distance + skimage morphology
7. Full federated training runs across all 6 datasets / ~19 clients
8. Evaluation: Dice-vs-ε curve, n=10 seeds, Wilcoxon signed-rank + Holm correction

## Why start with DRIVE

DRIVE (Digital Retinal Images for Vessel Extraction) is the smallest, simplest
dataset in the suite — 2D RGB, 40 images total, single binary vessel mask, no
volumetric slicing needed. It's the fastest path to a working end-to-end
single-client pipeline before the other five datasets (with their own loader
quirks) are wired in.

## Environment

Target: Kaggle single P100 GPU (16 GB VRAM), Kaggle's default working directory
layout (`/kaggle/input`, `/kaggle/working`). See `scripts/phase0_verify_env.py`.

```bash
pip install -r requirements.txt
python scripts/phase0_verify_env.py
python scripts/phase0_verify_data.py --dataset drive --root /kaggle/input/drive-dataset
```

## Repo layout

```
FedHiDiff/
├── configs/
│   ├── base.yaml                  # global paths, seeds, logging
│   ├── datasets/
│   │   ├── drive.yaml             # fully specified — Phase 0/1 target
│   │   ├── chase_db1.yaml         # stub, filled in Phase 1
│   │   ├── kvasir_seg.yaml        # stub, filled in Phase 1
│   │   ├── cvc_clinicdb.yaml      # stub, filled in Phase 1
│   │   ├── brats2024_gli.yaml     # stub, filled in Phase 1 (needs slicing config)
│   │   └── synapse.yaml           # stub, filled in Phase 1 (needs slicing config)
│   ├── clients/
│   │   └── client_map.yaml        # size-aware client map, DRIVE filled, rest TODO
│   ├── model/
│   │   ├── ldm_backbone.yaml      # placeholder — Phase 2
│   │   └── lora.yaml              # placeholder — Phase 3
│   ├── federated/
│   │   ├── fedbn.yaml             # placeholder — Phase 4
│   │   └── scaffold.yaml          # placeholder — Phase 4 (non-private arm only)
│   ├── privacy/
│   │   └── dp_sgd.yaml            # placeholder — Phase 5
│   └── crs/
│       └── crs_gating.yaml        # placeholder — Phase 6
├── src/
│   ├── data/                      # Phase 1
│   ├── models/{ldm,lora,hidiff_blocks}/   # Phase 2–3
│   ├── federated/                 # Phase 4
│   ├── privacy/                   # Phase 5
│   ├── crs/                       # Phase 6
│   ├── engine/                    # Phase 7 (trainer/evaluator)
│   └── utils/                     # seeding, logging, metrics — used from Phase 0 on
├── scripts/
│   ├── phase0_verify_env.py       # checks CUDA, package versions, disk/VRAM
│   └── phase0_verify_data.py      # checks DRIVE folder structure + counts + shapes
├── notebooks/                     # Kaggle notebook cells, one per phase
├── outputs/{checkpoints,logs,figures}/   # gitignored
├── requirements.txt
└── .gitignore
```

## Design decisions locked so far (carried into every phase's configs)

- Central LDM pretraining, per-node LoRA fine-tuning
- FedBN as the headline aggregation strategy (not FedAvg); SCAFFOLD scoped to the
  non-private arm only
- Asymmetric DP-SGD: formal (ε, δ)-DP on the backbone (Opacus), empirical
  memorization auditing on LoRA adapters
- CRS gating: KID in a medical-pretrained feature space + PyRadiomics radiomic
  feature distance + skimage morphological checks
- Axial-only 3D→2D slicing for BraTS/Synapse
- Size-aware client map, ~19 simulated clients across the 6 datasets
- BraTS-specific nested label hierarchy structural penalty (WT/TC/ET)
- n=10 seeds (floor of n=9 for Wilcoxon signed-rank + Holm correction validity)
- Contribution framing: "the only version deployable under real data-sharing
  constraints," shown via a Dice-vs-ε curve