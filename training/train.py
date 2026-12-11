"""High-level training coordinator.

Batch handling, epoch execution, losses, configuration, and checkpoints live in
their own modules. This file connects those pieces into the public
``train_model`` workflow.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW, Optimizer

from training.checkpoints import load_model_checkpoint, save_checkpoint
from training.config import EpochMetrics, TrainingConfig, TrainingResult
from training.epochs import evaluate, train_one_epoch
from training.losses import CombinedCrossEntropyDiceLoss


def train_model(
    model: nn.Module,
    train_loader: Iterable[Any],
    *,
    validation_loader: Iterable[Any] | None = None,
    config: TrainingConfig,
    device: str | torch.device | None = None,
    optimizer: Optimizer | None = None,
) -> TrainingResult:
    """Train on ``(images, masks)`` batches and save the selected weights.

    With validation, early stopping selects the epoch with the lowest
    validation loss and restores that model state before returning. Without
    validation, every epoch updates the checkpoint and the final epoch is kept.
    The input loader is responsible for image scaling and normalization.
    """
    if train_loader is None:
        raise ValueError("train_loader no puede ser None.")

    selected_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(selected_device)
    if optimizer is None:
        optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

    criterion = CombinedCrossEntropyDiceLoss(
        config.class_weights,
        ce_weight=config.ce_weight,
        dice_weight=config.dice_weight,
        ignore_index=config.ignore_index,
    ).to(selected_device)

    checkpoint_path = Path(config.checkpoint_path)
    history: list[EpochMetrics] = []
    best_validation_loss = float("inf")
    best_epoch: int | None = None
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, config.epochs + 1):
        train_run = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            selected_device,
            epoch=epoch,
        )

        validation_run = None
        if validation_loader is not None:
            validation_run = evaluate(
                model,
                validation_loader,
                criterion,
                selected_device,
                epoch=epoch,
            )

        history.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=train_run.loss,
                validation_loss=(
                    None if validation_run is None else validation_run.loss
                ),
                train_batches=train_run.batches,
                train_samples=train_run.samples,
                validation_batches=(
                    0 if validation_run is None else validation_run.batches
                ),
                validation_samples=(
                    0 if validation_run is None else validation_run.samples
                ),
            )
        )

        if validation_run is None:
            # Without validation, there is no evidence for choosing an epoch.
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                config,
                epoch=epoch,
                validation_loss=None,
            )
            continue

        if validation_run.loss < best_validation_loss - config.min_delta:
            best_validation_loss = validation_run.loss
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                config,
                epoch=epoch,
                validation_loss=validation_run.loss,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                stopped_early = epoch < config.epochs
                break

    if not history:
        raise RuntimeError("El entrenamiento no completó ninguna época.")

    if validation_loader is not None:
        if best_epoch is None:
            raise RuntimeError("No se llegó a guardar ningún checkpoint de validación.")
        load_model_checkpoint(model, checkpoint_path, map_location=selected_device)

    model.eval()
    return TrainingResult(
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_loss=(None if best_epoch is None else best_validation_loss),
        stopped_early=stopped_early,
        checkpoint_path=checkpoint_path,
    )


__all__ = [
    "EpochMetrics",
    "TrainingConfig",
    "TrainingResult",
    "load_model_checkpoint",
    "train_model",
]
