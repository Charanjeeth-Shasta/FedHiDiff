"""
Reusable deterministic split utilities for datasets with no official
train/val split and no patient/case grouping (e.g. Kvasir-SEG, CVC-ClinicDB).
For datasets that DO need leakage-safe grouping (e.g. CHASE_DB1's patient-wise
split), splits stay hardcoded per-config instead of using this — grouping
logic is dataset-specific, not generic.
"""
import random
from typing import List, Tuple


def seeded_random_split(
    case_ids: List[str],
    train_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    """Deterministically shuffle `case_ids` with `seed` and split by `train_ratio`.
    Same seed + same input list always produces the same split — reproducible
    across sessions without needing to hardcode the resulting id lists.
    """
    ids = sorted(case_ids)  # sort first so shuffle result doesn't depend on
                            # filesystem listing order, which can vary
    rng = random.Random(seed)
    rng.shuffle(ids)
    split_idx = int(train_ratio * len(ids))
    return ids[:split_idx], ids[split_idx:]