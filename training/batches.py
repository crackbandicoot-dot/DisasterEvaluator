from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from models.model.contracts import NUM_CLASSES, validate_training_batch


def unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept the agreed tuple batch or a mapping with named tensors."""
    if isinstance(batch, Mapping):
        if "images" not in batch or "masks" not in batch:
            raise ValueError("Los lotes tipo mapping deben incluir 'images' y 'masks'.")
        images, masks = batch["images"], batch["masks"]
    elif isinstance(batch, (tuple, list)) and len(batch) == 2:
        images, masks = batch
    else:
        raise TypeError(
            "Cada lote debe ser (images, masks) o un mapping con esas dos claves."
        )

    if not isinstance(images, torch.Tensor) or not isinstance(masks, torch.Tensor):
        raise TypeError("images y masks deben ser tensores de PyTorch.")
    return images, masks


def prepare_batch(
    batch: Any, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a loader batch, then move images and integer masks to device."""
    images, masks = unpack_batch(batch)
    validate_training_batch(images, masks)
    return (
        images.to(device=device, non_blocking=True),
        masks.to(device=device, dtype=torch.long, non_blocking=True),
    )


def validate_model_output(
    logits: torch.Tensor,
    images: torch.Tensor,
    *,
    batch_index: int,
    phase: str,
) -> None:
    expected = (images.shape[0], NUM_CLASSES, images.shape[-2], images.shape[-1])
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected:
        shape = (
            tuple(logits.shape)
            if isinstance(logits, torch.Tensor)
            else type(logits).__name__
        )
        raise ValueError(
            f"{phase}, lote {batch_index}: el modelo debe devolver logits {expected}; "
            f"se recibió {shape}."
        )
    if not logits.is_floating_point():
        raise TypeError(f"{phase}, lote {batch_index}: logits debe ser flotante.")
    if logits.device != images.device:
        raise ValueError(
            f"{phase}, lote {batch_index}: logits e imágenes están en dispositivos distintos."
        )
