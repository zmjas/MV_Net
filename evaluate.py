from __future__ import annotations

import os
from typing import List

import torch

from mvnet.config import build_argparser, config_from_args
from mvnet.data import build_fold_dataloaders
from mvnet.engine import aggregate_fold_results, evaluate_all_masks, save_json
from mvnet.factory import build_model
from mvnet.settings import INCLUDE_HD95


def _parse_fold(value: str) -> List[int]:
    if value.lower() == "all":
        return [0, 1, 2]
    number = int(value)
    if number not in (1, 2, 3):
        raise ValueError("--fold must be 1, 2, 3, or all.")
    return [number - 1]


def _load_and_evaluate(cfg, fold_index, checkpoint_path, device, include_hd95):
    loaders, _ = build_fold_dataloaders(cfg, fold_index=fold_index, include_train=False)
    model = build_model().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_fold = checkpoint.get("fold")
    if checkpoint_fold is not None and int(checkpoint_fold) != fold_index + 1:
        raise ValueError(
            f"Checkpoint is for fold {checkpoint_fold}, not requested fold {fold_index + 1}."
        )
    model.load_state_dict(checkpoint["model"], strict=True)
    result = evaluate_all_masks(
        model,
        loaders["eval"],
        device,
        include_hd95=include_hd95,
    )
    result["fold"] = fold_index + 1
    result["checkpoint"] = os.path.abspath(checkpoint_path)
    return result


def main() -> None:
    parser = build_argparser("Evaluate MV-Net held-out folds on all 15 modality combinations.")
    parser.add_argument("--fold", default="all", help="1, 2, 3, or all.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for a single fold.")
    parser.add_argument(
        "--checkpoint-root",
        default=None,
        help="Root containing fold_1..fold_3/checkpoints/last.pt.",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = config_from_args(args)
    fold_indices = _parse_fold(args.fold)
    if len(fold_indices) == 1 and not args.checkpoint:
        raise ValueError("A single-fold evaluation requires --checkpoint.")
    if len(fold_indices) == 3 and args.checkpoint:
        raise ValueError("Use --checkpoint-root when evaluating all folds.")

    requested_device = str(cfg["train"].get("device", "cuda"))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    checkpoint_root = args.checkpoint_root or cfg["output_dir"]
    results = []
    for fold_index in fold_indices:
        checkpoint_path = args.checkpoint or os.path.join(
            checkpoint_root,
            f"fold_{fold_index + 1}",
            "checkpoints",
            "last.pt",
        )
        result = _load_and_evaluate(
            cfg,
            fold_index,
            checkpoint_path,
            device,
            include_hd95=INCLUDE_HD95,
        )
        results.append(result)
        if len(fold_indices) == 3:
            save_json(
                os.path.join(cfg["output_dir"], f"fold_{fold_index + 1}", "evaluation.json"),
                result,
            )

    payload = aggregate_fold_results(results) if len(results) == 3 else results[0]
    output_path = args.output or os.path.join(
        cfg["output_dir"],
        "crossval_results.json" if len(results) == 3 else f"fold_{fold_indices[0] + 1}/evaluation.json",
    )
    save_json(output_path, payload)
    print(f"Saved evaluation to {output_path}")


if __name__ == "__main__":
    main()
