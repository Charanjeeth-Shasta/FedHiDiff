"""fedhidiff/federated/partition.py - case-level client partitioner (Phase 4.1).

Dirichlet here skews HOW MANY cases of each dataset a client gets (quantity / domain-mix
skew), not label distributions. That is the feature shift FedBN targets.
"""
import json
import os

import numpy as np


def _counts(n, p, min_each):
    k = len(p)
    rest = n - k * min_each
    if rest < 0:
        raise ValueError(f"{n} cases cannot give {min_each} to each of {k} clients")
    raw = np.asarray(p, dtype=float) * rest
    cnt = np.floor(raw).astype(int)
    order = np.argsort(-(raw - cnt), kind="stable")
    cnt[order[: rest - cnt.sum()]] += 1          # largest-remainder rounding
    return cnt + min_each


def partition_ids(ids, n_clients, regime, alpha, seed, min_each):
    rng = np.random.default_rng(seed)
    ids = sorted(ids)
    ids = [ids[i] for i in rng.permutation(len(ids))]
    if regime == "equal":
        p, min_each = np.full(n_clients, 1.0 / n_clients), 0
    elif regime == "dirichlet":
        p = rng.dirichlet([alpha] * n_clients)
    else:
        raise ValueError(f"unknown regime: {regime}")
    out, s = [], 0
    for c in _counts(len(ids), p, min_each):
        out.append(ids[s:s + c])
        s += c
    return out


def make_partition(client_map_path="configs/clients/client_map.yaml",
                   dataset_config_dir="configs/datasets",
                   regime=None, alpha=None, seed=None, out_path=None):
    from scripts.train_merit_pretrain import default_case_ids, load_yaml
    cm = load_yaml(client_map_path)
    pc = cm["partition"]
    regime = regime or pc["regime"]
    alpha = pc["alpha"] if alpha is None else alpha
    seed = pc["seed"] if seed is None else seed
    cids, K = cm["client_ids"], cm["n_clients"]
    assert len(cids) == K

    part = {c: {} for c in cids}
    for i, name in enumerate(cm["datasets"]):
        cfg = load_yaml(f"{dataset_config_dir}/{name}.yaml")
        ids = default_case_ids(name, cfg, "train")
        chunks = partition_ids(ids, K, regime, alpha, [seed, i], pc["min_cases"][name])
        for c, ch in zip(cids, chunks):
            part[c][name] = ch

    if out_path is None:
        tag = f"equal_s{seed}" if regime == "equal" else f"dirichlet_a{alpha}_s{seed}"
        out_path = f"configs/clients/partition_{tag}.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"regime": regime, "alpha": alpha, "seed": seed, "clients": part}, f, indent=1)
    return part, out_path


def load_partition(path):
    with open(path) as f:
        return json.load(f)["clients"]