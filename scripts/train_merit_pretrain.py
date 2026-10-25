"""
scripts/train_merit_pretrain.py

Entrypoint for MERIT standalone pretraining (stage 2). Reads
configs/model/hidiff_backbone.yaml plus each dataset's own
configs/datasets/<name>.yaml, builds the 5 datasets (BraTS excluded - still
TODO_PHASE_1) + CentralDataLoader, builds MeritInterface, and runs
training/merit_pretrain.py's loop.

ASSUMPTION FLAG: only DriveDataset's constructor signature was independently
confirmed earlier in this project. The other 4 builders below mirror that
same shape (root, split, case_ids, resize_to, ...) - if a real signature
differs, this fails loudly with a TypeError naming the bad kwarg, not silently.
"""

import argparse
import os

import yaml
import torch
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedhidiff_data.central_dataloader import CentralDataLoader
from utils.augment import make_transform   
from training.merit_pretrain import build_merit, train_merit_standalone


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
    from fedhidiff_data.chase_db1_dataset import CHASEDB1Dataset
    d = cfg["dataset"]
    case_ids = d["split"]["train_case_ids"] if split == "train" else d["split"]["val_case_ids"]
    return CHASEDB1Dataset(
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
        image_format=d["format"],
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

def ensure_maxvit_weights(config):
    """Copies MaxViT weights from wherever you attached them on Kaggle
    (config['merit']['pretrained_maxvit_dir']) into ./pretrained_pth/maxvit/ -
    the hardcoded relative path the vendored MERIT code's own
    load_pretrained_weights() expects. Call once, before building MeritInterface."""
    import shutil
    m = config["merit"]
    dest_dir = "./pretrained_pth/maxvit/"
    os.makedirs(dest_dir, exist_ok=True)
    for filename in m["maxvit_checkpoints"].values():
        src = os.path.join(m["pretrained_maxvit_dir"], filename)
        dst = os.path.join(dest_dir, filename)
        if not os.path.exists(dst):
            shutil.copy(src, dst)

def build_dataset(name, dataset_config_path, split="train", augment=False):
    cfg = load_yaml(dataset_config_path)
    ds = DATASET_BUILDERS[name](cfg, split)
    if augment and split == "train":
        if hasattr(ds, "transform"):
            ds.transform = make_transform(name)
        else:
            print(f"WARNING: {name} has no transform hook; augmentation NOT applied")
    return ds

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    parser.add_argument("--dataset_config_dir", default="configs/datasets")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_steps", type=int, default=5000,
                        help="optimizer steps (each = accum_steps micro-batches)")
    parser.add_argument("--accum_steps", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=250)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--weighting", default="sqrt", choices=["by_size", "sqrt", "uniform"])
    parser.add_argument("--min_weight", type=float, default=0.0)
    parser.add_argument("--save_path", default="./outputs/checkpoints/merit_pretrain")
    parser.add_argument("--resume", default=None, help="latest.pth: full state (model+optimizer+scheduler+step)")
    parser.add_argument("--init_ckpt", default=None, help="weights-only warm start with a fresh schedule")
    parser.add_argument("--latest_every", type=int, default=1000)
    parser.add_argument("--exclude", nargs="*", default=[], help="datasets held out of pretraining")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_yaml(args.backbone_config)

    ensure_maxvit_weights(config)

    datasets = {
    name: build_dataset(name, f"{args.dataset_config_dir}/{name}.yaml", split="train",
                        augment=not args.no_augment)
    for name in DATASET_BUILDERS if name not in args.exclude
    }
    central_loader = CentralDataLoader(
        datasets, batch_size=args.batch_size, num_workers=args.num_workers,
        weighting=args.weighting, min_weight=args.min_weight,
    )

    model = build_merit(config, device)
    if args.init_ckpt:
        sd = torch.load(args.init_ckpt, map_location=device)
        model.load_state_dict(sd.get("model", sd))
    final_ckpt = train_merit_standalone(
        model, central_loader, device,
        lr=args.lr, max_steps=args.max_steps, save_path=args.save_path,
        accum_steps=args.accum_steps, warmup_steps=args.warmup_steps,
        save_every=args.save_every, latest_every=args.latest_every, resume=args.resume
    )
    print(f"MERIT pretraining done. Final checkpoint: {final_ckpt}")


if __name__ == "__main__":
    main()