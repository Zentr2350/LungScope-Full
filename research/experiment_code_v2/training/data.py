import csv
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import rotate, InterpolationMode


class CachedDataset(Dataset):
    def __init__(self, processed, task, split):
        self.path = Path(processed)
        self.task = task
        source = 'lungs' if task == 'classification' else task
        self.indices = np.load(self.path/f'{source}_{split.lower()}_indices.npy')
        self.x = None
        self.y = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.x is None:
            source = 'classifier' if self.task == 'classification' else self.task
            self.x = np.load(self.path/(source+'_images.npy'), mmap_mode='r')
            self.y = np.load(self.path/('lungs_labels.npy' if self.task == 'classification' else self.task+'_masks.npy'), mmap_mode='r')
        j = int(self.indices[i])
        x = torch.from_numpy(np.array(self.x[j], copy=True))[None]
        if self.task == 'classification':
            # Public codes Normal, Non-COVID, COVID-19 -> original network logits.
            y = torch.tensor((0, 2, 1)[int(self.y[j])], dtype=torch.long)
        else:
            y = torch.from_numpy(np.array(self.y[j], copy=True))[None]
        return x, y, j

    def __getstate__(self):
        state = self.__dict__.copy(); state['x'] = state['y'] = None
        return state


def worker_seed(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)


def loader(processed, task, split, batch_size, seed, workers=0):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(CachedDataset(processed, task, split), batch_size=batch_size,
                      shuffle=split == 'Train', num_workers=workers,
                      generator=g, worker_init_fn=worker_seed,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)


def prepare_batch(x, y, task, device, augment=False):
    x = x.to(device, non_blocking=True).float().div_(255.)
    y = y.to(device, non_blocking=True)
    if task != 'classification':
        y = y.float()
    if augment:
        flips = torch.rand(len(x), device=device) < .5
        x[flips] = x[flips].flip(-1)
        if task != 'classification':
            y[flips] = y[flips].flip(-1)
        # One reproducible angle per minibatch; image/mask receive the same geometry.
        angle = random.uniform(-10, 10)
        x = rotate(x, angle, InterpolationMode.BILINEAR)
        if task != 'classification':
            y = rotate(y, angle, InterpolationMode.NEAREST)
    if task == 'classification':
        nonzero = x.abs() > 1e-6
        x = ((x-.4226432144641876)/.8053731322288513)*nonzero
    return x.contiguous(memory_format=torch.channels_last), y
