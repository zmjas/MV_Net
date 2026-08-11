from __future__ import annotations

import gc
import os
from typing import Dict, List

import torch
from torch.cuda.amp import GradScaler

from mvnet.config import build_argparser, config_from_args
from mvnet.data import build_fold_dataloaders, discover_cases, make_three_folds, save_fold_manifest
from mvnet.engine import (
    aggregate_fold_results,
    evaluate_all_masks,
    save_checkpoint,
    save_json,
    train_one_epoch,
)
from mvnet.factory import build_model
from mvnet.settings import INCLUDE_HD95


def _parse_fold(value: str) -> List[int]:
    if value.lower() == "all":
        return [0, 1, 2]
    try:
        fold_number = int(value)
    except ValueError as exc:
        raise ValueError("--fold must be 1, 2, 3, or all.") from exc
    if fold_number not in (1, 2, 3):
        raise ValueError("--fold must be 1, 2, 3, or all.")
    return [fold_number - 1]


def _build_writer(fold_dir: str):
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(os.path.join(fold_dir, "tensorboard"))
    except Exception:
        return None


def _device_from_config(cfg: Dict) -> torch.device:
    requested = str(cfg["train"].get("device", "cuda"))
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def train_fold(cfg: Dict, fold_index: int, device: torch.device) -> Dict[str, object]:
    loaders, _ = build_fold_dataloaders(cfg, fold_index=fold_index, include_train=True)
    fold_dir = os.path.join(cfg["output_dir"], f"fold_{fold_index + 1}")
    checkpoint_dir = os.path.join(fold_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    save_json(os.path.join(fold_dir, "config.json"), cfg)

    model = build_model().to(device)
    # The paper explicitly reports Adam rather than AdamW.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["train"].get("lr", 1e-4)),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-5)),
    )
    scaler = GradScaler(
        enabled=bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    )
    writer = _build_writer(fold_dir)
    history: List[Dict[str, object]] = []
    epochs = int(cfg["train"].get("epochs", 1000))
    save_every = int(cfg["train"].get("save_every", 100))
    evaluate_every = int(cfg["train"].get("evaluate_every", 0))

    print(
        f"Fold {fold_index + 1}/3: {len(loaders['train'].dataset)} training patients, "
        f"{len(loaders['eval'].dataset)} held-out patients"
    )
    for epoch in range(1, epochs + 1):
        train_values = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            cfg,
            device,
            scaler,
            epoch,
        )
        record: Dict[str, object] = {"epoch": epoch, "train": train_values}
        if writer is not None:
            for key, value in train_values.items():
                writer.add_scalar(f"train/{key}", value, epoch)

        # Optional monitoring never selects a checkpoint from the held-out fold.
        if evaluate_every > 0 and epoch % evaluate_every == 0:
            monitoring = evaluate_all_masks(
                model,
                loaders["eval"],
                device,
                include_hd95=False,
            )
            record["heldout_monitoring"] = monitoring

        history.append(record)
        save_json(os.path.join(fold_dir, "history.json"), {"fold": fold_index + 1, "epochs": history})
        save_checkpoint(
            os.path.join(checkpoint_dir, "last.pt"),
            model,
            optimizer,
            epoch,
            cfg,
            fold_index,
        )
        if save_every > 0 and epoch % save_every == 0:
            save_checkpoint(
                os.path.join(checkpoint_dir, f"epoch_{epoch:04d}.pt"),
                model,
                optimizer,
                epoch,
                cfg,
                fold_index,
            )

    result = evaluate_all_masks(
        model,
        loaders["eval"],
        device,
        include_hd95=INCLUDE_HD95,
    )
    result["fold"] = fold_index + 1
    result["checkpoint"] = os.path.join(checkpoint_dir, "last.pt")
    save_json(os.path.join(fold_dir, "evaluation.json"), result)
    if writer is not None:
        writer.close()
    return result


def main() -> None:
    parser = build_argparser("Train MV-Net with patient-level three-fold cross-validation.")
    parser.add_argument(
        "--fold",
        default="all",
        help="One-based fold number (1, 2, 3) or 'all' (default).",
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    folds_to_run = _parse_fold(args.fold)
    device = _device_from_config(cfg)

    cases = discover_cases(cfg["data"]["root"])
    folds = make_three_folds(cases)
    save_fold_manifest(
        os.path.join(cfg["output_dir"], "folds.json"),
        folds,
    )

    results = []
    for fold_index in folds_to_run:
        results.append(train_fold(cfg, fold_index, device))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    if len(results) == 3:
        aggregate = aggregate_fold_results(results)
        aggregate["protocol"] = "two folds train, one fold evaluate; three rotations"
        save_json(os.path.join(cfg["output_dir"], "crossval_results.json"), aggregate)
        print(f"Saved three-fold aggregate to {cfg['output_dir']}/crossval_results.json")
    else:
        print(f"Saved fold result to {cfg['output_dir']}/fold_{folds_to_run[0] + 1}/evaluation.json")


if __name__ == "__main__":
    main()
