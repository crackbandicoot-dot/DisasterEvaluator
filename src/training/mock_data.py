"""MockDataLoader: muestras aleatorias fijas, agrupadas en lotes por un DataLoader real."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from models.model.contracts import IGNORE_INDEX, NUM_CLASSES


class MockDataLoader:
    def __init__(self, num_batches=4, batch_size=2, size=64, ignore_fraction=0.2, seed=0):
        num_samples = num_batches * batch_size
        gen = torch.Generator().manual_seed(seed)

        images = torch.rand(num_samples, 2, 3, size, size, generator=gen)
        masks = torch.randint(0, NUM_CLASSES, (num_samples, size, size), generator=gen)
        ignored = torch.rand(num_samples, size, size, generator=gen) < ignore_fraction
        masks[ignored] = IGNORE_INDEX

        self.loader = DataLoader(
            TensorDataset(images, masks),
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
        )

    def __iter__(self):
        return iter(self.loader)

    def __len__(self):
        return len(self.loader)
