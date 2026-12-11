from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from training.batches import prepare_batch, validate_model_output
from training.losses import CombinedCrossEntropyDiceLoss


@dataclass(frozen=True)
class EpochRun:
    loss: float
    batches: int
    samples: int


def _run_epoch(
    model: nn.Module,
    loader: Iterable[Any],
    criterion: CombinedCrossEntropyDiceLoss,
    device: torch.device,
    *,
    epoch: int,
    phase: str,
    optimizer: Optimizer | None,
) -> EpochRun:
    is_training = optimizer is not None
    model.train(mode=is_training)
    weighted_loss_sum = 0.0
    batch_count = 0
    sample_count = 0
    grad_context = torch.enable_grad() if is_training else torch.no_grad()

    with grad_context:
        for batch_index, batch in enumerate(loader, start=1):
            images, masks = prepare_batch(batch, device)
            if is_training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            validate_model_output(
                logits, images, batch_index=batch_index, phase=phase
            )
            try:
                loss = criterion(logits, masks)
            except (ValueError, TypeError, FloatingPointError) as exc:
                raise RuntimeError(
                    f"época {epoch}, {phase}, lote {batch_index}: {exc}"
                ) from exc

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = int(images.shape[0])
            weighted_loss_sum += float(loss.detach().item()) * batch_size
            sample_count += batch_size
            batch_count += 1

    if batch_count == 0 or sample_count == 0:
        raise ValueError(f"La época {epoch} de {phase} no procesó ningún lote.")
    return EpochRun(
        loss=weighted_loss_sum / sample_count,
        batches=batch_count,
        samples=sample_count,
    )


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[Any],
    criterion: CombinedCrossEntropyDiceLoss,
    optimizer: Optimizer,
    device: torch.device,
    *,
    epoch: int,
) -> EpochRun:
    return _run_epoch(
        model,
        loader,
        criterion,
        device,
        epoch=epoch,
        phase="entrenamiento",
        optimizer=optimizer,
    )


def evaluate(
    model: nn.Module,
    loader: Iterable[Any],
    criterion: CombinedCrossEntropyDiceLoss,
    device: torch.device,
    *,
    epoch: int,
) -> EpochRun:
    return _run_epoch(
        model,
        loader,
        criterion,
        device,
        epoch=epoch,
        phase="validación",
        optimizer=None,
    )
