from __future__ import annotations

from itertools import combinations
from typing import Iterable, List

import numpy as np
import torch


def all_non_empty_masks(num_modalities: int = 4) -> np.ndarray:
    masks: List[np.ndarray] = []
    for count in range(1, num_modalities + 1):
        for indices in combinations(range(num_modalities), count):
            mask = np.zeros(num_modalities, dtype=np.bool_)
            mask[list(indices)] = True
            masks.append(mask)
    return np.asarray(masks, dtype=np.bool_)


MODALITY_MASKS = all_non_empty_masks(4)


def sample_mask(batch_size: int, device=None) -> torch.Tensor:
    indices = np.random.choice(len(MODALITY_MASKS), size=batch_size)
    result = torch.from_numpy(MODALITY_MASKS[indices]).bool()
    return result.to(device) if device is not None else result


def parse_mask(text: str) -> torch.Tensor:
    values = [item.strip().lower() for item in text.split(",")]
    if len(values) != 4 or any(item not in {"0", "1", "false", "true"} for item in values):
        raise ValueError("Mask must contain four comma-separated 0/1 values.")
    mask = torch.tensor([item in {"1", "true"} for item in values], dtype=torch.bool)
    if not bool(mask.any()):
        raise ValueError("At least one modality must be available.")
    return mask


def mask_name(mask: Iterable[bool], modalities: Iterable[str]) -> str:
    names = [name for available, name in zip(mask, modalities) if bool(available)]
    return "+".join(names) if names else "none"

