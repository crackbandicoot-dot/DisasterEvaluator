"""Optimizador, una época y bucle de épocas."""

import shutil
from logging import getLogger
from pathlib import Path

import torch

from .config import TrainingConfig

logger = getLogger(__name__)


def build_optimizer(model, config: TrainingConfig):
    return torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
    )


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


def _save_resume_state(path, model, optimizer, scheduler, epoch, best_loss, train_losses):
    """Guarda todo lo necesario para reanudar el entrenamiento."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    torch.save(
        {
            "model": _unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_validation_loss": best_loss,
            "train_losses": train_losses,
        },
        tmp_path,
    )
    tmp_path.replace(path)  # evita un archivo a medias si se corta la sesión


def _load_resume_state(path, model, optimizer, scheduler):
    """Restaura el estado. Devuelve (época inicial, mejor pérdida, historial)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    _unwrap(model).load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return state["epoch"] + 1, state["best_validation_loss"], state["train_losses"]


def train(
    model,
    loader,
    optimizer,
    loss_fn,
    config: TrainingConfig,
    validation_loader=None,
    checkpoint_path=None,
):
    """Entrena y conserva el checkpoint con menor pérdida de validación."""
    model.to(config.device)
    loss_fn.to(config.device)
    checkpoint_path = Path(checkpoint_path or config.checkpoint_path)
    last_path = checkpoint_path.with_name("last_checkpoint.pth")
    train_losses = []
    best_validation_loss = float("inf")
    start_epoch = 0

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=config.lr_min,
    )

    if config.resume_from:
        start_epoch, best_validation_loss, train_losses = _load_resume_state(
            config.resume_from, model, optimizer, scheduler
        )
        # Trae el mejor modelo anterior, que está junto al checkpoint
        previous_best = Path(config.resume_from).with_name(checkpoint_path.name)
        if previous_best.exists() and not checkpoint_path.exists():
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(previous_best, checkpoint_path)
        logger.info(f"Resuming at epoch {start_epoch}")

    for epoch in range(start_epoch, config.epochs):
        train_losses.append(
            run_epoch(model, loader, optimizer, loss_fn, config.device)
        )
        scheduler.step()

        if validation_loader is not None:
            validation_loss = evaluate_epoch(
                model, validation_loader, loss_fn, config.device
            )

            logger.info(
                f"Epoch {epoch}, train loss is {train_losses[epoch]}, "
                f"validation loss is {validation_loss}, "
                f"lr is {optimizer.param_groups[0]['lr']}"
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                _save_model_state(model, checkpoint_path)

        _save_resume_state(
            last_path, model, optimizer, scheduler,
            epoch, best_validation_loss, train_losses,
        )

    if validation_loader is None:
        _save_model_state(model, checkpoint_path)
    elif checkpoint_path.exists():
        _unwrap(model).load_state_dict(
            torch.load(
                checkpoint_path, map_location=config.device, weights_only=True
            )
        )
    else:
        logger.warning("No best model file found, keeping the last weights")
    model.eval()
    return train_losses