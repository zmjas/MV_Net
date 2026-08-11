from __future__ import annotations

import glob
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .masks import MODALITY_MASKS
from ..settings import (
    CROP_SIZE,
    DATA_FORMAT,
    FILE_SUFFIXES,
    LABEL_SUFFIX,
    MODALITIES,
    NORMALIZE,
    NUM_FOLDS,
    NUM_WORKERS,
    PIN_MEMORY,
)


def _brats_label_map(segmentation: np.ndarray) -> np.ndarray:
    segmentation = segmentation.astype(np.int64, copy=True)
    segmentation[segmentation == 4] = 3
    return segmentation


def _normalize(volume: np.ndarray, mode: str, eps: float = 1e-8) -> np.ndarray:
    volume = volume.astype(np.float32, copy=False)
    if mode == "none":
        return volume
    if mode == "minmax":
        low, high = float(volume.min()), float(volume.max())
        return ((volume - low) / (high - low + eps)).astype(np.float32)
    if mode != "zscore_nonzero":
        raise ValueError(f"Unknown normalization mode: {mode}")
    foreground = volume != 0
    result = np.zeros_like(volume, dtype=np.float32)
    if foreground.any():
        values = volume[foreground]
        result[foreground] = (values - values.mean()) / (values.std() + eps)
    return result


def discover_cases(data_root: str) -> List[str]:
    """Discover every patient before constructing mutually exclusive folds."""
    root = os.path.abspath(os.path.expanduser(str(data_root)))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"BraTS data root does not exist: {root}")
    if DATA_FORMAT != "nii":
        raise RuntimeError("MV-Net is fixed to NIfTI input.")
    candidates = glob.glob(os.path.join(root, "**", f"*{LABEL_SUFFIX}.nii"), recursive=True)
    candidates += glob.glob(
        os.path.join(root, "**", f"*{LABEL_SUFFIX}.nii.gz"), recursive=True
    )
    cases = sorted({os.path.dirname(path) for path in candidates})
    if not cases:
        raise FileNotFoundError(f"No NIfTI BraTS cases found under {root}")
    return sorted(cases)


def make_three_folds(cases: Sequence[str]) -> List[List[str]]:
    """Split the sorted patient list into three balanced, mutually exclusive folds."""
    unique_cases = sorted(set(cases))
    if len(unique_cases) < NUM_FOLDS:
        raise ValueError("Three-fold cross-validation requires at least three patients.")
    folds = [unique_cases[index::NUM_FOLDS] for index in range(NUM_FOLDS)]
    flattened = [case for fold in folds for case in fold]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(unique_cases):
        raise RuntimeError("Internal error: folds are not mutually exclusive and exhaustive.")
    return folds


def _case_id(case: str) -> str:
    return os.path.basename(str(case).rstrip("/\\"))


def save_fold_manifest(path: str, folds: Sequence[Sequence[str]]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    payload = {
        "protocol": "patient-level three-fold cross-validation",
        "folds": [
            {
                "fold": index + 1,
                "num_cases": len(fold),
                "evaluation_cases": [_case_id(case) for case in fold],
            }
            for index, fold in enumerate(folds)
        ],
    }
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)


class BraTSDataset(Dataset):
    """BraTS NIfTI dataset returning [4, D, H, W] volumes."""

    def __init__(
        self,
        root: str,
        cases: Sequence[str],
        train: bool = True,
        fixed_mask: Optional[Sequence[bool]] = None,
    ) -> None:
        self.root = os.path.abspath(os.path.expanduser(root))
        self.cases = list(cases)
        self.modalities = list(MODALITIES)
        self.file_suffixes = list(FILE_SUFFIXES)
        self.crop_size = CROP_SIZE
        self.data_format = DATA_FORMAT
        self.train = bool(train)
        self.normalize = NORMALIZE
        self.fixed_mask = fixed_mask
        self.label_suffix = LABEL_SUFFIX

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int):
        image, label, case_id = self._load_nii(self.cases[index])

        image, label = self._crop(image, label)
        if self.train:
            image, label = self._augment(image, label)
            modality_mask = self._random_mask()
        else:
            modality_mask = self._evaluation_mask(index)
        return (
            torch.from_numpy(np.ascontiguousarray(image)).float(),
            torch.from_numpy(np.ascontiguousarray(label)).long(),
            torch.from_numpy(np.asarray(modality_mask, dtype=np.bool_)),
            case_id,
        )

    @staticmethod
    def _resolve_nii_file(case_dir: str, case_id: str, suffix: str) -> str:
        candidates = []
        for separator in ("_", "-"):
            candidates.extend(
                [
                    os.path.join(case_dir, f"{case_id}{separator}{suffix}.nii.gz"),
                    os.path.join(case_dir, f"{case_id}{separator}{suffix}.nii"),
                ]
            )
        candidates.extend(sorted(glob.glob(os.path.join(case_dir, f"*_{suffix}.nii*"))))
        candidates.extend(sorted(glob.glob(os.path.join(case_dir, f"*-{suffix}.nii*"))))
        for path in candidates:
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(f"Missing NIfTI suffix '{suffix}' in {case_dir}")

    def _load_nii(self, case: str) -> Tuple[np.ndarray, np.ndarray, str]:
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError("NIfTI input requires nibabel; install requirements.txt.") from exc
        case_dir = case if os.path.isabs(case) else os.path.join(self.root, case)
        case_id = _case_id(case_dir)
        volumes = []
        for suffix in self.file_suffixes:
            path = self._resolve_nii_file(case_dir, case_id, suffix)
            volumes.append(_normalize(nib.load(path).get_fdata(), self.normalize))
        label_path = self._resolve_nii_file(case_dir, case_id, self.label_suffix)
        label = _brats_label_map(nib.load(label_path).get_fdata())

        # nibabel provides [H, W, D]; the network consumes [C, D, H, W].
        image = np.stack(volumes, axis=0).transpose(0, 3, 1, 2)
        label = label.transpose(2, 0, 1)
        return image.astype(np.float32), label.astype(np.int64), case_id

    def _crop(self, image: np.ndarray, label: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        depth, height, width = label.shape
        crop_depth, crop_height, crop_width = self.crop_size
        pad_depth = max(crop_depth - depth, 0)
        pad_height = max(crop_height - height, 0)
        pad_width = max(crop_width - width, 0)
        if pad_depth or pad_height or pad_width:
            image_padding = (
                (0, 0),
                (pad_depth // 2, pad_depth - pad_depth // 2),
                (pad_height // 2, pad_height - pad_height // 2),
                (pad_width // 2, pad_width - pad_width // 2),
            )
            image = np.pad(image, image_padding, mode="constant")
            label = np.pad(label, image_padding[1:], mode="constant")
            depth, height, width = label.shape
        if self.train:
            start_depth = random.randint(0, depth - crop_depth) if depth > crop_depth else 0
            start_height = random.randint(0, height - crop_height) if height > crop_height else 0
            start_width = random.randint(0, width - crop_width) if width > crop_width else 0
        else:
            start_depth = (depth - crop_depth) // 2
            start_height = (height - crop_height) // 2
            start_width = (width - crop_width) // 2
        image = image[
            :,
            start_depth : start_depth + crop_depth,
            start_height : start_height + crop_height,
            start_width : start_width + crop_width,
        ]
        label = label[
            start_depth : start_depth + crop_depth,
            start_height : start_height + crop_height,
            start_width : start_width + crop_width,
        ]
        return image, label

    @staticmethod
    def _augment(image: np.ndarray, label: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        for image_axis in (1, 2, 3):
            if random.random() < 0.5:
                image = np.flip(image, axis=image_axis)
                label = np.flip(label, axis=image_axis - 1)
        if random.random() < 0.5:
            scales = np.random.uniform(0.9, 1.1, size=(image.shape[0], 1, 1, 1)).astype(np.float32)
            shifts = np.random.uniform(-0.1, 0.1, size=(image.shape[0], 1, 1, 1)).astype(np.float32)
            foreground = image != 0
            perturbed = image * scales + shifts
            image = np.where(foreground, perturbed, 0.0)
        return image, label

    def _random_mask(self) -> np.ndarray:
        if self.fixed_mask is not None:
            return np.asarray(self.fixed_mask, dtype=np.bool_)
        return MODALITY_MASKS[np.random.randint(len(MODALITY_MASKS))]

    def _evaluation_mask(self, index: int) -> np.ndarray:
        if self.fixed_mask is not None:
            return np.asarray(self.fixed_mask, dtype=np.bool_)
        return MODALITY_MASKS[index % len(MODALITY_MASKS)]


def build_fold_dataloaders(
    cfg: Dict,
    fold_index: int,
    include_train: bool = True,
) -> Tuple[Dict[str, DataLoader], List[List[str]]]:
    if fold_index not in (0, 1, 2):
        raise ValueError("fold_index must be 0, 1, or 2.")
    data_cfg = cfg["data"]
    cases = discover_cases(data_cfg["root"])
    folds = make_three_folds(cases)
    evaluation_cases = folds[fold_index]
    training_cases = [
        case
        for index, fold in enumerate(folds)
        if index != fold_index
        for case in fold
    ]
    if set(training_cases) & set(evaluation_cases):
        raise RuntimeError("Patient leakage detected between training and evaluation subsets.")

    common = dict(root=data_cfg["root"])
    evaluation_set = BraTSDataset(cases=evaluation_cases, train=False, **common)
    loader_args = dict(
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )
    loaders: Dict[str, DataLoader] = {
        "eval": DataLoader(
            evaluation_set,
            batch_size=int(cfg["train"].get("eval_batch_size", 1)),
            shuffle=False,
            **loader_args,
        )
    }
    if include_train:
        training_set = BraTSDataset(cases=training_cases, train=True, **common)
        loaders["train"] = DataLoader(
            training_set,
            batch_size=int(cfg["train"]["batch_size"]),
            shuffle=True,
            drop_last=False,
            **loader_args,
        )
    return loaders, folds
