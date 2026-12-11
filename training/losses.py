from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from models.model.contracts import IGNORE_INDEX, NUM_CLASSES


def class_weights_from_counts(
    counts: Sequence[int] | torch.Tensor,
    *,
    power: float = 0.5,
) -> torch.Tensor:
    """Return mean-one inverse-frequency weights from training-pixel counts.

    Counts must come only from the training split. The inverse-square-root
    default gives minority classes more weight without using full inverse
    frequency. Missing classes raise an error because their weights need an
    explicit decision.
    """
    values = torch.as_tensor(counts, dtype=torch.float64)
    if values.ndim != 1 or values.numel() != NUM_CLASSES:
        raise ValueError(f"counts debe tener {NUM_CLASSES} elementos, uno por clase.")
    if not torch.isfinite(values).all() or torch.any(values < 0):
        raise ValueError("counts debe contener valores finitos no negativos.")
    if torch.any(values == 0):
        missing = torch.where(values == 0)[0].tolist()
        raise ValueError(
            "No se pueden calcular pesos para clases sin píxeles de entrenamiento; "
            f"clases ausentes: {missing}."
        )
    if not math.isfinite(power) or power <= 0:
        raise ValueError("power debe ser un número finito mayor que cero.")

    weights = values.pow(-power)
    weights /= weights.mean()
    return weights.to(dtype=torch.float32)


def _validate_loss_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_classes: int,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate tensors and return integer targets, valid mask, safe logits."""
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
        shape = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
        raise ValueError(f"logits debe tener forma [B, C, N, N]; se recibió {shape}.")
    if not isinstance(targets, torch.Tensor) or targets.ndim != 3:
        shape = tuple(targets.shape) if isinstance(targets, torch.Tensor) else type(targets).__name__
        raise ValueError(f"targets debe tener forma [B, N, N]; se recibió {shape}.")

    expected = (logits.shape[0], logits.shape[2], logits.shape[3])
    if tuple(targets.shape) != expected:
        raise ValueError(f"targets debe tener forma {expected}; se recibió {tuple(targets.shape)}.")
    if logits.shape[1] != num_classes:
        raise ValueError(
            f"logits debe tener {num_classes} canales; se recibió {logits.shape[1]}."
        )
    if not logits.is_floating_point():
        raise TypeError("logits debe ser un tensor de punto flotante.")
    if logits.device != targets.device:
        raise ValueError("logits y targets deben estar en el mismo dispositivo.")
    if targets.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError("targets debe contener IDs enteros de clase.")

    targets = targets.long()
    valid = targets != ignore_index
    if not torch.any(valid).item():
        raise ValueError(
            f"El lote no contiene píxeles válidos (ignore_index={ignore_index})."
        )
    invalid = valid & ((targets < 0) | (targets >= num_classes))
    if torch.any(invalid).item():
        invalid_values = torch.unique(targets[invalid]).detach().cpu().tolist()
        raise ValueError(
            f"targets contiene IDs fuera de 0..{num_classes - 1}: {invalid_values}."
        )

    valid_logits = logits.permute(0, 2, 3, 1)[valid]
    if not torch.isfinite(valid_logits).all().item():
        raise FloatingPointError("logits contiene valores no finitos en píxeles válidos.")

    # Ignored pixels cannot affect CE or Dice, even if their logits are non-finite.
    safe_logits = logits.masked_fill(~valid.unsqueeze(1), 0.0)
    return targets, valid, safe_logits


class WeightedCrossEntropyLoss(nn.Module):
    """Per-pixel weighted Cross Entropy over raw logits and integer labels."""

    def __init__(
        self,
        class_weights: Sequence[float] | torch.Tensor,
        *,
        ignore_index: int = IGNORE_INDEX,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        weights = torch.as_tensor(class_weights, dtype=torch.float32)
        if weights.ndim != 1 or weights.numel() != num_classes:
            raise ValueError(
                f"class_weights debe tener {num_classes} valores, uno por clase."
            )
        if not torch.isfinite(weights).all() or torch.any(weights <= 0):
            raise ValueError("Todos los pesos de clase deben ser finitos y positivos.")
        self.register_buffer("class_weights", weights)
        self.ignore_index = int(ignore_index)
        self.num_classes = int(num_classes)

    def _compute(
        self,
        targets: torch.Tensor,
        safe_logits: torch.Tensor,
    ) -> torch.Tensor:
        loss = F.cross_entropy(
            safe_logits,
            targets,
            weight=self.class_weights.to(
                device=safe_logits.device, dtype=safe_logits.dtype
            ),
            ignore_index=self.ignore_index,
        )
        if loss.ndim != 0 or not torch.isfinite(loss).item():
            raise FloatingPointError("Cross Entropy no produjo una pérdida escalar finita.")
        return loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets, _, safe_logits = _validate_loss_inputs(
            logits,
            targets,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        return self._compute(targets, safe_logits)


class MulticlassDiceLoss(nn.Module):
    """Soft multiclass Dice, pooled over valid pixels in the whole batch.

    Classes absent from the valid target pixels in this batch are omitted from
    the class average. The background class participates whenever it is present.
    """

    def __init__(
        self,
        *,
        ignore_index: int = IGNORE_INDEX,
        num_classes: int = NUM_CLASSES,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        if not math.isfinite(smooth) or smooth <= 0:
            raise ValueError("smooth debe ser finito y mayor que cero.")
        self.ignore_index = int(ignore_index)
        self.num_classes = int(num_classes)
        self.smooth = float(smooth)

    def _compute(
        self,
        targets: torch.Tensor,
        valid: torch.Tensor,
        safe_logits: torch.Tensor,
    ) -> torch.Tensor:
        probabilities = safe_logits.softmax(dim=1)
        valid_channels = valid.unsqueeze(1)
        probabilities = probabilities.masked_fill(~valid_channels, 0.0)

        # One-hot is only an internal Dice representation; CE receives integer IDs.
        dice_targets = F.one_hot(
            targets.masked_fill(~valid, 0), num_classes=self.num_classes
        ).permute(0, 3, 1, 2).to(dtype=probabilities.dtype)
        dice_targets = dice_targets.masked_fill(~valid_channels, 0.0)

        reduce_dims = (0, 2, 3)
        intersection = (probabilities * dice_targets).sum(dim=reduce_dims)
        predicted_pixels = probabilities.sum(dim=reduce_dims)
        true_pixels = dice_targets.sum(dim=reduce_dims)
        present_classes = true_pixels > 0
        dice_scores = (2.0 * intersection + self.smooth) / (
            predicted_pixels + true_pixels + self.smooth
        )
        loss = 1.0 - dice_scores[present_classes].mean()
        if loss.ndim != 0 or not torch.isfinite(loss).item():
            raise FloatingPointError("Dice no produjo una pérdida escalar finita.")
        return loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets, valid, safe_logits = _validate_loss_inputs(
            logits,
            targets,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        return self._compute(targets, valid, safe_logits)


class CombinedCrossEntropyDiceLoss(nn.Module):
    """Weighted sum of Cross Entropy and multiclass Dice losses."""

    def __init__(
        self,
        class_weights: Sequence[float] | torch.Tensor,
        *,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: int = IGNORE_INDEX,
        num_classes: int = NUM_CLASSES,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        if not math.isfinite(ce_weight) or ce_weight < 0:
            raise ValueError("ce_weight debe ser finito y no negativo.")
        if not math.isfinite(dice_weight) or dice_weight < 0:
            raise ValueError("dice_weight debe ser finito y no negativo.")
        weight_sum = ce_weight + dice_weight
        if not math.isfinite(weight_sum) or weight_sum <= 0:
            raise ValueError("Al menos un coeficiente de pérdida debe ser positivo.")

        self.cross_entropy = WeightedCrossEntropyLoss(
            class_weights,
            ignore_index=ignore_index,
            num_classes=num_classes,
        )
        self.dice = MulticlassDiceLoss(
            ignore_index=ignore_index,
            num_classes=num_classes,
            smooth=smooth,
        )
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)
        self.num_classes = int(num_classes)

    @property
    def class_weights(self) -> torch.Tensor:
        return self.cross_entropy.class_weights

    def components(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        targets, valid, safe_logits = _validate_loss_inputs(
            logits,
            targets,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        return (
            self.cross_entropy._compute(targets, safe_logits),
            self.dice._compute(targets, valid, safe_logits),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy, dice = self.components(logits, targets)
        weight_sum = self.ce_weight + self.dice_weight
        loss = (
            self.ce_weight * cross_entropy + self.dice_weight * dice
        ) / weight_sum
        if loss.ndim != 0 or not torch.isfinite(loss).item():
            raise FloatingPointError("La pérdida combinada no es un escalar finito.")
        return loss
