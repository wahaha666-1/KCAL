"""Small utilities used by the KCAL training entry point."""
import random
from types import SimpleNamespace

import numpy as np
import torch


class AverageMeter:
    def __init__(self):
        self.value_sum = 0.0
        self.count = 0

    @property
    def value_avg(self):
        return self.value_sum / self.count if self.count else 0.0

    def update(self, value, count):
        self.value_sum += float(value) * count
        self.count += count


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def dict_to_namespace(value):
    return SimpleNamespace(**{
        key: dict_to_namespace(item) if isinstance(item, dict) else item
        for key, item in value.items()
    })


def to_serializable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    return value
