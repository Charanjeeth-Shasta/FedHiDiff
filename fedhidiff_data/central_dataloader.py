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
                 weighting="by_size", min_weight=0.0, seed=None):
        """
        ...
        weighting: "by_size" (prob. proportional to dataset length),
            "sqrt" (proportional to sqrt of length; dampens large datasets so
            tiny ones like DRIVE/CHASE_DB1 still get visited), or "uniform".
        min_weight: optional per-dataset probability floor (e.g. 0.05),
            applied after weighting, then renormalized.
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
            raw = [sizes[n] for n in self.names]
        elif weighting == "sqrt":
            raw = [sizes[n] ** 0.5 for n in self.names]
        elif weighting == "uniform":
            raw = [1.0] * len(self.names)
        else:
            raise ValueError(f"unknown weighting: {weighting}")

        total = sum(raw)
        weights = [r / total for r in raw]
        if min_weight > 0:
            weights = [max(w, min_weight) for w in weights]
            total = sum(weights)
            weights = [w / total for w in weights]
        self.weights = weights
        print("CentralDataLoader sampling weights:",
              {n: round(w, 3) for n, w in zip(self.names, self.weights)})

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