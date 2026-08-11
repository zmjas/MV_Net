from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast

try:
    from tqdm import tqdm
except ImportError:  # Keep basic CLI operation available in minimal debug environments.
    def tqdm(iterable, *args, **kwargs):
        del args, kwargs
        return iterable

from .data.masks import MODALITY_MASKS, mask_name
from .losses import mvnet_loss
from .metrics import RegionMeter, dice_score, hausdorff_distance_95
from .settings import MODALITIES


def train_one_epoch(
    model,
    loader,
    optimizer,
    cfg,
    device,
    scaler: GradScaler,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    running: Dict[str, float] = {}
    progress = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    for image, target, modality_mask, _ in progress:
        image = image.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        modality_mask = modality_mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            outputs = model(image, modality_mask)
            loss, values = mvnet_loss(outputs, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=float(cfg["train"].get("grad_clip", 12.0)),
        )
        scaler.step(optimizer)
        scaler.update()

        for key, value in values.items():
            running[key] = running.get(key, 0.0) + value
        if hasattr(progress, "set_postfix"):
            progress.set_postfix(loss=f"{values['loss']:.4f}")
    return {key: value / max(len(loader), 1) for key, value in running.items()}


@torch.no_grad()
def evaluate_mask(
    model,
    loader,
    device,
    fixed_mask,
    include_hd95: bool = False,
) -> Dict[str, object]:
    model.eval()
    dice_meter = RegionMeter()
    hd95_values: Dict[str, List[float]] = {"WT": [], "TC": [], "ET": []}
    for image, target, _, _ in tqdm(loader, desc="evaluate", leave=False):
        image = image.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        mask = torch.as_tensor(fixed_mask, dtype=torch.bool, device=device).view(1, -1)
        mask = mask.repeat(image.shape[0], 1)
        prediction = model.predict_missing(image, mask).argmax(dim=1)
        for sample_index in range(image.shape[0]):
            sample_prediction = prediction[sample_index : sample_index + 1]
            sample_target = target[sample_index : sample_index + 1]
            dice_meter.update(dice_score(sample_prediction, sample_target))
            if include_hd95:
                values = hausdorff_distance_95(sample_prediction, sample_target)
                for region, value in values.items():
                    if np.isfinite(value):
                        hd95_values[region].append(value)
    result: Dict[str, object] = {"dice": dice_meter.average()}
    if include_hd95:
        result["hd95"] = {
            region: (float(np.mean(values)) if values else float("inf"))
            for region, values in hd95_values.items()
        }
        result["hd95_valid_counts"] = {
            region: len(values) for region, values in hd95_values.items()
        }
    return result


@torch.no_grad()
def evaluate_all_masks(
    model,
    loader,
    device,
    include_hd95: bool = False,
) -> Dict[str, object]:
    results: Dict[str, object] = {
        "num_cases": len(loader.dataset),
        "masks": {},
    }
    for mask in MODALITY_MASKS:
        results["masks"][mask_name(mask, MODALITIES)] = evaluate_mask(
            model,
            loader,
            device,
            fixed_mask=mask,
            include_hd95=include_hd95,
        )
    mask_results = list(results["masks"].values())
    results["average_over_masks"] = {
        "dice": {
            region: float(np.mean([entry["dice"][region] for entry in mask_results]))
            for region in ("WT", "TC", "ET")
        }
    }
    results["average_over_masks"]["dice"]["mean"] = float(
        np.mean(list(results["average_over_masks"]["dice"].values()))
    )
    if include_hd95:
        results["average_over_masks"]["hd95"] = {}
        for region in ("WT", "TC", "ET"):
            finite_values = [
                entry["hd95"][region]
                for entry in mask_results
                if np.isfinite(entry["hd95"][region])
            ]
            results["average_over_masks"]["hd95"][region] = (
                float(np.mean(finite_values)) if finite_values else float("inf")
            )
    return results


def aggregate_fold_results(fold_results: List[Dict[str, object]]) -> Dict[str, object]:
    if not fold_results:
        raise ValueError("No fold results were supplied.")
    total_cases = sum(int(result["num_cases"]) for result in fold_results)
    if total_cases == 0:
        raise ValueError("Cannot aggregate empty folds.")
    mask_names = list(fold_results[0]["masks"].keys())
    aggregate: Dict[str, object] = {"num_cases": total_cases, "num_folds": len(fold_results), "masks": {}}
    for name in mask_names:
        entry: Dict[str, object] = {"dice": {}}
        for region in ("WT", "TC", "ET"):
            entry["dice"][region] = sum(
                int(result["num_cases"]) * float(result["masks"][name]["dice"][region])
                for result in fold_results
            ) / total_cases
        if all("hd95" in result["masks"][name] for result in fold_results):
            entry["hd95"] = {}
            entry["hd95_valid_counts"] = {}
            for region in ("WT", "TC", "ET"):
                values = [
                    (
                        int(
                            result["masks"][name]
                            .get("hd95_valid_counts", {})
                            .get(region, result["num_cases"])
                        ),
                        float(result["masks"][name]["hd95"][region]),
                    )
                    for result in fold_results
                    if np.isfinite(float(result["masks"][name]["hd95"][region]))
                ]
                denominator = sum(weight for weight, _ in values)
                entry["hd95"][region] = (
                    sum(weight * value for weight, value in values) / denominator
                    if denominator
                    else float("inf")
                )
                entry["hd95_valid_counts"][region] = denominator
        aggregate["masks"][name] = entry
    aggregate_mask_results = list(aggregate["masks"].values())
    aggregate["average_over_masks"] = {
        "dice": {
            region: float(
                np.mean([entry["dice"][region] for entry in aggregate_mask_results])
            )
            for region in ("WT", "TC", "ET")
        }
    }
    aggregate["average_over_masks"]["dice"]["mean"] = float(
        np.mean(list(aggregate["average_over_masks"]["dice"].values()))
    )
    if all("hd95" in entry for entry in aggregate_mask_results):
        aggregate["average_over_masks"]["hd95"] = {}
        for region in ("WT", "TC", "ET"):
            finite_values = [
                entry["hd95"][region]
                for entry in aggregate_mask_results
                if np.isfinite(entry["hd95"][region])
            ]
            aggregate["average_over_masks"]["hd95"][region] = (
                float(np.mean(finite_values)) if finite_values else float("inf")
            )
    return aggregate


def save_checkpoint(
    path: str,
    model,
    optimizer,
    epoch: int,
    cfg: Dict,
    fold_index: int,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": int(epoch),
            "fold": int(fold_index) + 1,
            "config": cfg,
        },
        path,
    )


def save_json(path: str, payload: Dict) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=True)
