import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
from fedhidiff.federated.partition import make_partition
from scripts.train_merit_pretrain import default_case_ids, load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default=None, choices=[None, "equal", "dirichlet"])
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--client_map", default="configs/clients/client_map.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    a = ap.parse_args()

    part, path = make_partition(a.client_map, a.dataset_config_dir, a.regime, a.alpha, a.seed)
    cm = load_yaml(a.client_map)
    names, cids = cm["datasets"], cm["client_ids"]

    print(f"{'dataset':<14}" + "".join(f"{c:>8}" for c in cids) + f"{'total':>8}")
    for n in names:
        row = [len(part[c][n]) for c in cids]
        full = default_case_ids(n, load_yaml(f"{a.dataset_config_dir}/{n}.yaml"), "train")
        flat = [x for c in cids for x in part[c][n]]
        assert len(flat) == len(set(flat)) == len(full) and set(flat) == set(full), f"{n}: bad partition"
        assert all(r > 0 for r in row), f"{n}: empty client"
        print(f"{n:<14}" + "".join(f"{r:>8}" for r in row) + f"{sum(row):>8}")
    print(f"OK: disjoint, full coverage, no empty client. saved {path}")


if __name__ == "__main__":
    main()