"""utils/augment.py - joint image/mask augmentation for the transform(image=, mask=) hooks."""
import random
import numpy as np


class JointAugment:
    def __init__(self, flip=True, rot90=True, intensity=True):
        self.flip, self.rot90, self.intensity = flip, rot90, intensity

    def __call__(self, image, mask):
        if self.rot90:
            k = random.randint(0, 3)
            if k:
                image, mask = np.rot90(image, k, axes=(0, 1)), np.rot90(mask, k, axes=(0, 1))
        if self.flip:
            if random.random() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                image, mask = image[::-1], mask[::-1]
        if self.intensity:
            image = np.clip(image, 0, 1) ** random.uniform(0.8, 1.25)
            image = np.clip(image * random.uniform(0.85, 1.15), 0, 1)
        return {"image": np.ascontiguousarray(image, dtype=np.float32),
                "mask": np.ascontiguousarray(mask)}


AUGMENT_CONFIG = {
    "drive":        dict(flip=True,  rot90=True,  intensity=True),
    "chase_db1":    dict(flip=True,  rot90=True,  intensity=True),
    "kvasir_seg":   dict(flip=True,  rot90=True,  intensity=True),
    "cvc_clinicdb": dict(flip=True,  rot90=True,  intensity=True),
    "synapse":      dict(flip=False, rot90=False, intensity=True),
}


def make_transform(name):
    return JointAugment(**AUGMENT_CONFIG[name])