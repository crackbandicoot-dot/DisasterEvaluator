from __future__ import annotations

import copy
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from training.config import TrainingConfig


def _cpu_snapshot(value: Any) -> Any:
    """Copy checkpoint values while detaching every tensor onto CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, OrderedDict):
        snapshot = OrderedDict(
            (key, _cpu_snapshot(item)) for key, item in value.items()
        )
        if hasattr(value, "_metadata"):
            snapshot._metadata = _cpu_snapshot(value._metadata)
        return snapshot
    if isinstance(value, dict):
        return {key: _cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_snapshot(item) for item in value)
    return copy.deepcopy(value)


def save_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    config: TrainingConfig,
    *,
    epoch: int,
    validation_loss: float | None,
) -> Path:
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_config = asdict(config)
    saved_config["checkpoint_path"] = str(config.checkpoint_path)
    payload = {
        "model_state_dict": _cpu_snapshot(model.state_dict()),
        "optimizer_state_dict": _cpu_snapshot(optimizer.state_dict()),
        "epoch": epoch,
        "validation_loss": validation_loss,
        "config": saved_config,
    }
    torch.save(payload, path)
    return path


def load_model_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a trainer checkpoint or a plain model state_dict."""
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=True
        )
    except TypeError:  # Compatibility with older supported PyTorch releases.
        checkpoint = torch.load(checkpoint_path, map_location=map_location)

    if not isinstance(checkpoint, Mapping):
        raise ValueError("El checkpoint debe contener un mapping de pesos.")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict, Mapping):
        raise ValueError("El checkpoint no contiene un model_state_dict válido.")
    model.load_state_dict(state_dict)
    return dict(checkpoint)
