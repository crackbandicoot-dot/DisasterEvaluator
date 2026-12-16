"""Función de pérdida: cross-entropy con pesos por clase e ignore_index=255."""

import torch
from torch import nn

from models.model.contracts import IGNORE_INDEX


def build_loss(class_weights: list[float]) -> nn.CrossEntropyLoss:
    weight = torch.tensor(class_weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=weight, ignore_index=IGNORE_INDEX)
