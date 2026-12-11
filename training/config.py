from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from models.model.contracts import IGNORE_INDEX, NUM_CLASSES


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters and checkpoint destination."""

    class_weights: tuple[float, ...]
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    ce_weight: float = 0.5
    dice_weight: float = 0.5
    patience: int = 5
    min_delta: float = 0.0
    ignore_index: int = IGNORE_INDEX
    checkpoint_path: str | Path = Path("checkpoints/best_model.pth")

    def __post_init__(self) -> None:
        if len(self.class_weights) != NUM_CLASSES:
            raise ValueError(f"class_weights debe tener {NUM_CLASSES} valores.")
        weights = torch.as_tensor(self.class_weights, dtype=torch.float64)
        if not torch.isfinite(weights).all().item() or torch.any(weights <= 0).item():
            raise ValueError("class_weights debe contener valores finitos y positivos.")
        if (
            not isinstance(self.epochs, int)
            or isinstance(self.epochs, bool)
            or self.epochs < 1
        ):
            raise ValueError("epochs debe ser al menos 1.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate debe ser finito y mayor que cero.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay debe ser finito y no negativo.")
        if not math.isfinite(self.ce_weight) or self.ce_weight < 0:
            raise ValueError("ce_weight debe ser finito y no negativo.")
        if not math.isfinite(self.dice_weight) or self.dice_weight < 0:
            raise ValueError("dice_weight debe ser finito y no negativo.")
        weight_sum = self.ce_weight + self.dice_weight
        if not math.isfinite(weight_sum) or weight_sum <= 0:
            raise ValueError("Al menos uno de ce_weight o dice_weight debe ser positivo.")
        if (
            not isinstance(self.patience, int)
            or isinstance(self.patience, bool)
            or self.patience < 1
        ):
            raise ValueError("patience debe ser al menos 1.")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta debe ser finito y no negativo.")
        if self.ignore_index != IGNORE_INDEX:
            raise ValueError(f"Este proyecto requiere ignore_index={IGNORE_INDEX}.")


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    validation_loss: float | None
    train_batches: int
    train_samples: int
    validation_batches: int = 0
    validation_samples: int = 0


@dataclass(frozen=True)
class TrainingResult:
    history: tuple[EpochMetrics, ...]
    best_epoch: int | None
    best_validation_loss: float | None
    stopped_early: bool
    checkpoint_path: Path
