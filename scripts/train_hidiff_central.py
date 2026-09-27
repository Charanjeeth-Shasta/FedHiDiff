"""
scripts/train_hidiff_central.py

Entrypoint for the joint alternate-collaborative training loop (stage 3).
Same per-dataset builder functions as scripts/train_merit_pretrain.py - see
the ASSUMPTION FLAG there re: only DriveDataset's constructor signature was
independently confirmed; the other 4 mirror that shape and fail loudly
(TypeError naming the bad kwarg) if a real signature differs.

Requires --merit_checkpoint: the checkpoint produced by
scripts/train_merit_pretrain.py (stage 2). This script fine-tunes it jointly
with BBDM, it does not train MERIT from scratch.
"""

import argparse
import os
import shutil

import yaml
import torch
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedhidiff_data.central_dataloader import CentralDataLoader
from training.train_hidiff_central import build_bbdm, build_merit, build_diffusion, CentralTrainLoop


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _scan_ids(images_dir):
    return sorted(os.path.splitext(f)[0] for f in os.listdir(images_dir))


def _build_drive(cfg, split):
    from fedhidiff_data.drive_dataset import DriveDataset
    d = cfg["dataset"]
    case_ids = d["split"]["train_case_ids"] if split == "train" else d["split"]["val_case_ids"]
    return DriveDataset(
        root=d["source"]["root"],
        split=split,
        case_ids=case_ids,
        resize_to=tuple(d["resize_to"]),
        apply_fov_mask=d["apply_fov_mask"],
    )


def _build_chase_db1(cfg, split):
    from fedhidiff_data.chase_db1_dataset import ChaseDB1Dataset
    d = cfg["dataset"]
    case_ids = d["split"]["train_case_ids"] if split == "train" else d["split"]["val_case_ids"]
    return ChaseDB1Dataset(
        root=d["source"]["root"],
        split=split,
        case_ids=case_ids,
        resize_to=tuple(d["resize_to"]),
    )


def _build_kvasir_seg(cfg, split):
    from fedhidiff_data.kvasir_seg_dataset import KvasirSEGDataset
    from utils.splits import seeded_random_split
    d = cfg["dataset"]
    images_dir = os.path.join(d["source"]["root"], d["structure"]["images_dir"])
    all_ids = _scan_ids(images_dir)
    train_ids, val_ids = seeded_random_split(
        all_ids, seed=d["split"]["seed"], train_ratio=d["split"]["train_ratio"]
    )
    case_ids = train_ids if split == "train" else val_ids
    return KvasirSEGDataset(
        root=d["source"]["root"],
        split=split,
        case_ids=case_ids,
        resize_to=tuple(d["resize_to"]),
    )


def _build_cvc_clinicdb(cfg, split):
    from fedhidiff_data.cvc_clinicdb_dataset import CVCClinicDBDataset
    from utils.splits import seeded_random_split
    d = cfg["dataset"]
    images_dir = os.path.join(d["source"]["root"], d["structure"]["images_dir"])
    all_ids = _scan_ids(images_dir)
    train_ids, val_ids = seeded_random_split(
        all_ids, seed=d["split"]["seed"], train_ratio=d["split"]["train_ratio"]
    )
    case_ids = train_ids if split == "train" else val_ids
    return CVCClinicDBDataset(
        root=d["source"]["root"],
        split=split,
        case_ids=case_ids,
        format=d["format"],
        resize_to=tuple(d["resize_to"]),
    )


def _build_synapse(cfg, split):
    from fedhidiff_data.synapse_dataset import SynapseDataset
    d = cfg["dataset"]
    # SynapseDataset itself uses train/test, not train/val - the "val" case
    # here maps to its held-out test set
    internal_split = "train" if split == "train" else "test"
    case_ids = d["split"]["train_case_ids"] if split == "train" else d["split"]["test_case_ids"]
    return SynapseDataset(
        root=d["source"]["root"],
        split=internal_split,
        case_ids=case_ids,
        resize_to=tuple(d["resize_to"]),
    )


DATASET_BUILDERS = {
    "drive": _build_drive,
    "chase_db1": _build_chase_db1,
    "kvasir_seg": _build_kvasir_seg,
    "cvc_clinicdb": _build_cvc_clinicdb,
    "synapse": _build_synapse,
}


def build_dataset(name, dataset_config_path, split="train"):
    cfg = load_yaml(dataset_config_path)
    return DATASET_BUILDERS[name](cfg, split)


def ensure_maxvit_weights(config):
    """Copies MaxViT weights from wherever you attached them on Kaggle
    (config['merit']['pretrained_maxvit_dir']) into ./pretrained_pth/maxvit/ -
    the hardcoded relative path the vendored MERIT code's own
    load_pretrained_weights() expects. Call once, before building MeritInterface."""
    m = config["merit"]
    dest_dir = "./pretrained_pth/maxvit/"
    os.makedirs(dest_dir, exist_ok=True)
    for filename in m["maxvit_checkpoints"].values():
        src = os.path.join(m["pretrained_maxvit_dir"], filename)
        dst = os.path.join(dest_dir, filename)
        if not os.path.exists(dst):
            shutil.copy(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    parser.add_argument("--dataset_config_dir", default="configs/datasets")
    parser.add_argument("--merit_checkpoint", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_steps", type=int, default=40000)
    parser.add_argument("--save_path", default="./outputs/checkpoints/hidiff_central")
    parser.add_argument("--save_interval", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_yaml(args.backbone_config)

    ensure_maxvit_weights(config)

    datasets = {
        name: build_dataset(name, f"{args.dataset_config_dir}/{name}.yaml", split="train")
        for name in DATASET_BUILDERS
    }
    central_loader = CentralDataLoader(
        datasets, batch_size=args.batch_size, num_workers=args.num_workers
    )

    bbdm = build_bbdm(config)
    merit = build_merit(config, args.merit_checkpoint, device)
    diffusion = build_diffusion(config)

    loop = CentralTrainLoop(
        bbdm, merit, diffusion, central_loader, device,
        img_channels=config["bbdm"]["img_channels"],
        lr=args.lr, diff_weight=config["train"]["diff_weight"],
        save_path=args.save_path, save_interval=args.save_interval,
    )
    loop.run_loop(max_steps=args.max_steps)


if __name__ == "__main__":
    main()