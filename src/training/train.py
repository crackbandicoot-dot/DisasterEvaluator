"""Optimizador, una época y bucle de épocas."""

from pathlib import Path

import torch

from . import config
from logging import getLogger
logger = getLogger(__name__)

def build_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE, momentum=config.MOMENTUM)


def _unwrap(model):
    """Devuelve el modelo real si está envuelto en DataParallel (evita el prefijo `module.`)."""
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def run_epoch(model, loader, optimizer, loss_fn, device):
    """Recorre todos los lotes una vez. Devuelve la pérdida media de la época."""
    model.train()
    total = 0.0
    batches = 0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device).long()

        optimizer.zero_grad()
        loss = loss_fn(model(images), masks)
        if not torch.isfinite(loss):
            raise ValueError("La pérdida de entrenamiento no es finita.")
        loss.backward()
        optimizer.step()

        total += loss.item()
        batches += 1
    if batches == 0:
        raise ValueError("El DataLoader de entrenamiento está vacío.")
    return total / batches


def evaluate_epoch(model, loader, loss_fn, device):
    """Evalúa una época sin gradientes y devuelve la pérdida media por muestra."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device).long()
            loss = loss_fn(model(images), masks)
            if not torch.isfinite(loss):
                raise ValueError("La pérdida de validación no es finita.")
            batch_size = images.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size
    if total_samples == 0:
        raise ValueError("El DataLoader de validación está vacío.")
    return total_loss / total_samples


def _save_model_state(model, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        key: value.detach().cpu()
        for key, value in _unwrap(model).state_dict().items()
    }
    torch.save(state, checkpoint_path)


def train(
    model,
    loader,
    optimizer,
    loss_fn,
    validation_loader=None,
    checkpoint_path=None,
):
    """Entrena y conserva el checkpoint con menor pérdida de validación."""
    model.to(config.DEVICE)
    loss_fn.to(config.DEVICE)
    checkpoint_path = checkpoint_path or config.CHECKPOINT_PATH
    train_losses = []
    best_validation_loss = float("inf")

    for epoch in range(config.EPOCHS):
        train_losses.append(
            run_epoch(model, loader, optimizer, loss_fn, config.DEVICE)
        )
        if validation_loader is None:
            continue

        validation_loss = evaluate_epoch(
            model, validation_loader, loss_fn, config.DEVICE
        )
        
        logger.info(f"Epoch {epoch}, train loss is {train_losses[epoch]}, validation loss is {validation_loss}")
        
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            _save_model_state(model, checkpoint_path)

    if validation_loader is None:
        _save_model_state(model, checkpoint_path)
    else:
        _unwrap(model).load_state_dict(
            torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=True)
        )
    model.eval()
    return train_losses