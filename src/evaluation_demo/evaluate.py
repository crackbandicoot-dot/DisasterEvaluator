from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from data_pipeline.dataset import PairDataset, discover_pairs
from models.model.contracts import IGNORE_INDEX, NUM_CLASSES

CLASS_NAMES = ("fondo", "sin_dano", "dano_leve", "dano_grave", "destruido")


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Any]:
    """Calcula IoU y F1 por clase; ignora píxeles cuyo objetivo es `ignore_index`.

    `predictions` puede contener IDs [B, H, W] o logits [B, C, H, W].
    Las clases sin píxeles reales ni predichos se representan con `None` y no
    participan en los promedios macro de las clases de daño.
    """
    if num_classes != NUM_CLASSES:
        raise ValueError(f"Este proyecto requiere exactamente {NUM_CLASSES} clases.")
    if predictions.ndim == targets.ndim + 1:
        if predictions.shape[1] != num_classes:
            raise ValueError(
                f"Se esperaban {num_classes} canales de logits; "
                f"se recibieron {predictions.shape[1]}."
            )
        predictions = predictions.argmax(dim=1)
    return _metrics_from_confusion(
        _confusion_from_predictions(predictions, targets, num_classes, ignore_index)
    )


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evalúa un modelo sobre lotes `(images, masks)` y acumula métricas globales."""
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    model.eval()
    with torch.inference_mode():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES:
                raise ValueError(
                    f"El modelo debe devolver logits [B, {NUM_CLASSES}, H, W]; "
                    f"se recibió {tuple(logits.shape)}."
                )
            predicted = logits.argmax(dim=1)
            if tuple(predicted.shape) != tuple(masks.shape):
                raise ValueError(
                    "Las predicciones y máscaras deben tener la misma forma; "
                    f"recibidas {tuple(predicted.shape)} y {tuple(masks.shape)}."
                )
            confusion += _confusion_from_predictions(
                predicted, masks, NUM_CLASSES, IGNORE_INDEX
            ).cpu()
    return _metrics_from_confusion(confusion)


def _confusion_from_predictions(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> torch.Tensor:
    if predictions.shape != targets.shape:
        raise ValueError(
            "Predicciones y objetivos deben tener la misma forma después de "
            f"obtener las clases; recibidas {tuple(predictions.shape)} y "
            f"{tuple(targets.shape)}."
        )
    predicted = predictions.to(dtype=torch.int64).reshape(-1)
    target = targets.to(device=predicted.device, dtype=torch.int64).reshape(-1)
    valid = target != ignore_index
    if torch.any((target[valid] < 0) | (target[valid] >= num_classes)).item():
        raise ValueError(
            f"Los objetivos solo pueden contener clases 0-{num_classes - 1} o {ignore_index}."
        )
    if torch.any((predicted[valid] < 0) | (predicted[valid] >= num_classes)).item():
        raise ValueError(
            f"Las predicciones solo pueden contener clases 0-{num_classes - 1}."
        )
    encoded = num_classes * target[valid] + predicted[valid]
    return torch.bincount(encoded, minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def _metrics_from_confusion(confusion: torch.Tensor) -> dict[str, Any]:
    true_positive = confusion.diag().to(torch.float64)
    target_count = confusion.sum(dim=1).to(torch.float64)
    predicted_count = confusion.sum(dim=0).to(torch.float64)
    union = target_count + predicted_count - true_positive
    denominator = target_count + predicted_count

    per_class: dict[str, dict[str, int | float | None]] = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        has_union = union[class_id].item() > 0
        per_class[class_name] = {
            "iou": (
                (true_positive[class_id] / union[class_id]).item()
                if has_union
                else None
            ),
            "f1": (
                (2 * true_positive[class_id] / denominator[class_id]).item()
                if denominator[class_id].item() > 0
                else None
            ),
            "target_pixels": int(target_count[class_id].item()),
            "predicted_pixels": int(predicted_count[class_id].item()),
        }
    damage_classes = [
        per_class[name]
        for name in CLASS_NAMES[1:]
        if per_class[name]["iou"] is not None
    ]
    return {
        "per_class": per_class,
        "macro_damage_iou": _mean(metric["iou"] for metric in damage_classes),
        "macro_damage_f1": _mean(metric["f1"] for metric in damage_classes),
        "evaluated_pixels": int(confusion.sum().item()),
    }


def load_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    """Carga los pesos del modelo Siamese desde un state dict o checkpoint habitual."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: {checkpoint}")

    from models.model.siamese_unet import SiameseModel

    saved: Any = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(saved, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in saved:
                saved = saved[key]
                break
    if not isinstance(saved, dict) or not all(
        isinstance(key, str) for key in saved
    ):
        raise ValueError(f"El checkpoint no contiene un state dict válido: {checkpoint}")

    model = SiameseModel(encoder_weights=None).to(device)
    model.load_state_dict(saved, strict=True)
    model.eval()
    return model


def _mean(values: Any) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evalúa IoU y F1 por clase en un conjunto xBD."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path)
    parser.add_argument("--n", type=int, default=256, help="Tamaño cuadrado de entrada.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size debe ser positivo.")
    device = torch.device(args.device)
    samples = discover_pairs(args.images_dir, args.labels_dir)
    if not samples:
        parser.error("No se encontraron pares xBD completos para evaluar.")
    dataset = PairDataset(samples, n=args.n, mode="val")
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = load_model(args.checkpoint, device)
    print(json.dumps(evaluate_model(model, dataloader, device), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
