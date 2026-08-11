from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def region_masks(labels: torch.Tensor) -> Dict[str, torch.Tensor]:
    labels = labels.long()
    return {
        "WT": labels > 0,
        "TC": (labels == 1) | (labels == 3),
        "ET": labels == 3,
    }


def dice_score(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> Dict[str, float]:
    predicted_regions = region_masks(prediction)
    target_regions = region_masks(target)
    scores: Dict[str, float] = {}
    for region in ("WT", "TC", "ET"):
        predicted = predicted_regions[region].float()
        expected = target_regions[region].float()
        score = (2.0 * (predicted * expected).sum() + eps) / (
            predicted.sum() + expected.sum() + eps
        )
        scores[region] = float(score.detach().cpu())
    return scores


def _hd95_binary(prediction: np.ndarray, target: np.ndarray) -> float:
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError as exc:
        raise ImportError("HD95 evaluation requires scipy; install requirements.txt.") from exc
    if prediction.sum() == 0 and target.sum() == 0:
        return 0.0
    if prediction.sum() == 0 or target.sum() == 0:
        return float("inf")
    target_distance = distance_transform_edt(~target)
    prediction_distance = distance_transform_edt(~prediction)
    prediction_to_target = target_distance[prediction]
    target_to_prediction = prediction_distance[target]
    distances = np.concatenate([prediction_to_target, target_to_prediction])
    return float(np.percentile(distances, 95))


def hausdorff_distance_95(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    predicted_regions = region_masks(prediction)
    target_regions = region_masks(target)
    result: Dict[str, float] = {}
    for region in ("WT", "TC", "ET"):
        per_sample = []
        for batch_index in range(prediction.shape[0]):
            predicted = predicted_regions[region][batch_index].detach().cpu().numpy().astype(bool)
            expected = target_regions[region][batch_index].detach().cpu().numpy().astype(bool)
            per_sample.append(_hd95_binary(predicted, expected))
        finite = [value for value in per_sample if np.isfinite(value)]
        result[region] = float(np.mean(finite)) if finite else float("inf")
    return result


class RegionMeter:
    def __init__(self) -> None:
        self.total = {"WT": 0.0, "TC": 0.0, "ET": 0.0}
        self.count = 0

    def update(self, values: Dict[str, float], weight: int = 1) -> None:
        for region in self.total:
            self.total[region] += float(values[region]) * weight
        self.count += int(weight)

    def average(self) -> Dict[str, float]:
        if self.count == 0:
            return {region: 0.0 for region in self.total}
        return {region: value / self.count for region, value in self.total.items()}
