"""
datasets/central_dataloader.py

Combines the 5 per-dataset FedHiDiffDataset objects into one iterable that
train_hidiff_central.py and training/merit_pretrain.py consume directly.
Each yielded batch comes from a single dataset (channel count and K differ
per dataset, so batches can't be mixed at the sample level) - dataset choice
is randomized per batch, weighted by dataset size by default so a larger
dataset isn't proportionally under-visited over an epoch.

Injects a "dataset_name" string key into every batch - none of the individual
per-dataset Dataset classes (base_dataset.py contract: image/mask/case_id/
has_ground_truth) include this key themselves, since a single dataset object
has no need to know its own name. Runs as an infinite iterator (internally
resets any exhausted per-dataset loader) rather than raising StopIteration,
matching the while-loop-until-max_steps pattern already used in
train_hidiff_central.py / merit_pretrain.py.
"""

import random

from torch.utils.data import DataLoader


class CentralDataLoader:
    def __init__(self, datasets: dict, batch_size=4, num_workers=4,
                 weighting="by_size", seed=None):
        """
        datasets: {dataset_name: torch.utils.data.Dataset}, one entry per
            central dataset, e.g.:
            {"synapse": SynapseDataset(...), "drive": DriveDataset(...),
             "chase_db1": ChaseDB1Dataset(...), "kvasir_seg": KvasirSEGDataset(...),
             "cvc_clinicdb": CVCClinicDBDataset(...)}
        weighting: "by_size" (probability proportional to dataset length, so
            a full pass sees each sample roughly equally often) or "uniform"
            (each dataset picked with equal probability regardless of size).
        """
        self.names = list(datasets.keys())
        self.loaders = {
            name: DataLoader(ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
            for name, ds in datasets.items()
        }
        self.iters = {name: iter(loader) for name, loader in self.loaders.items()}

        sizes = {name: len(ds) for name, ds in datasets.items()}
        if weighting == "by_size":
            total = sum(sizes.values())
            self.weights = [sizes[name] / total for name in self.names]
        elif weighting == "uniform":
            self.weights = [1.0 / len(self.names)] * len(self.names)
        else:
            raise ValueError(f"unknown weighting: {weighting}")

        self._rng = random.Random(seed)

    def _next_batch_from(self, name):
        try:
            batch = next(self.iters[name])
        except StopIteration:
            self.iters[name] = iter(self.loaders[name])
            batch = next(self.iters[name])
        return batch

    def __iter__(self):
        return self

    def __next__(self):
        name = self._rng.choices(self.names, weights=self.weights, k=1)[0]
        batch = self._next_batch_from(name)
        batch["dataset_name"] = name
        return batch