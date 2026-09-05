"""
Reproducibility utilities. Seeds python `random`, numpy, and torch (CPU + all
CUDA devices) from a single entry point so every phase seeds identically.
"""
import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic_cudnn: bool = False) -> None:
    """Seed all RNG sources used across FedHiDiff.

    Args:
        seed: integer seed, one of configs/base.yaml -> reproducibility.seeds
        deterministic_cudnn: if True, forces cudnn deterministic algorithms.
            Slower — only use for final result-generating runs (Phase 8), not
            day-to-day development.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """Pass to DataLoader(worker_init_fn=seed_worker) so each dataloader
    worker process gets an independent, reproducible seed derived from
    torch's initial seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
