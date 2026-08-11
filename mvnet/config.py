from __future__ import annotations

import argparse
import os
from copy import deepcopy
from typing import Any, Dict

import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return cfg


def merge_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(cfg)
    for dotted_key, value in overrides.items():
        if value is None:
            continue
        target = merged
        keys = dotted_key.split(".")
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = value
    return merged


def build_argparser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--data-root", default=None, help="Override data.root.")
    parser.add_argument("--output-dir", default=None, help="Override output_dir.")
    parser.add_argument("--device", default=None, help="Override train.device.")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train.batch_size.")
    parser.add_argument("--lr", type=float, default=None, help="Override train.lr.")
    return parser


def config_from_args(args: argparse.Namespace, create_output: bool = True) -> Dict[str, Any]:
    cfg = merge_overrides(
        load_config(args.config),
        {
            "data.root": getattr(args, "data_root", None),
            "output_dir": getattr(args, "output_dir", None),
            "train.device": getattr(args, "device", None),
            "train.epochs": getattr(args, "epochs", None),
            "train.batch_size": getattr(args, "batch_size", None),
            "train.lr": getattr(args, "lr", None),
        },
    )
    if create_output:
        os.makedirs(cfg["output_dir"], exist_ok=True)
    return cfg
