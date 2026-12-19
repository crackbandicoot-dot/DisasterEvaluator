"""Puntuación xView2, aparte del resto del proyecto (no modifica nada existente).

La fórmula sigue el script oficial DIUx-xView/xView2_scoring (xview2_metrics.py):
    score = 0.3 * F1_localización + 0.7 * media_armónica(F1 de las 4 clases de daño)
    media_armónica = 4 / sum(1 / (f1 + 1e-6))
Los TP/FP/FN se suman sobre TODAS las imágenes (no se promedia por imagen).

Reglas oficiales que se reproducen:
  * Localización: edificio = predicción > 0 contra objetivo > 0.
  * Daño: solo se evalúan los píxeles que son edificio en el objetivo de daño (1-4);
    la predicción de daño solo cuenta donde se predijo edificio (con un modelo de 5 clases
    ya es así, porque edificio = clase > 0).
  * Imágenes de 1024x1024.

Decisión propia (el oficial no tiene 255 en sus objetivos, solo 0-4): los píxeles 255
("sin clasificar") cuentan como edificio para localización y se ignoran en daño.

Uso (desde src/):
    python -m evaluation_demo.xview2_score --checkpoint assets/best_model.pth \
        --images-dir <xbd>/test/images --labels-dir <xbd>/test/labels
    # o reproducir la validación del fold 0 de un conjunto de entrenamiento:
    python -m evaluation_demo.xview2_score --checkpoint assets/best_model.pth \
        --images-dir <xbd>/train/images --labels-dir <xbd>/train/labels --fold 0
    # --export carpeta/  escribe los PNG en el formato del scorer oficial, para
    # ejecutarlo tal cual y comparar:  python xview2_metrics.py carpeta/predictions carpeta/targets out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EPS = 1e-6
SIZE = 1024


def _counts(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """[TP, FN, FP] de dos máscaras booleanas."""
    return np.array(
        [(pred & target).sum(), (~pred & target).sum(), (pred & ~target).sum()], dtype=np.int64
    )


def _f1(tp: int, fn: int, fp: int) -> float:
    precision = tp / (tp + fp) if tp else 0.0
    recall = tp / (tp + fn) if tp else 0.0
    return 0.0 if precision == 0 or recall == 0 else 2 * precision * recall / (precision + recall)


class XView2Accumulator:
    """Acumula TP/FN/FP de localización y de las 4 clases de daño, imagen por imagen."""

    def __init__(self) -> None:
        self.loc = np.zeros(3, dtype=np.int64)
        self.dmg = np.zeros((4, 3), dtype=np.int64)
        self.images = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        """`pred` en 0-4 y `target` en 0-4 o 255, ambos [H, W]."""
        if pred.shape != target.shape or pred.shape != (SIZE, SIZE):
            raise ValueError(f"Se esperaban imágenes {SIZE}x{SIZE}; recibido {pred.shape} y {target.shape}.")
        self.loc += _counts(pred > 0, target > 0)
        in_building = (target >= 1) & (target <= 4)
        damage_pred, damage_target = pred[in_building], target[in_building]
        for i in range(4):
            self.dmg[i] += _counts(damage_pred == i + 1, damage_target == i + 1)
        self.images += 1

    def score(self) -> dict[str, float]:
        loc_f1 = _f1(*self.loc)
        f1s = [_f1(*row) for row in self.dmg]
        damage_f1 = len(f1s) / sum((f + EPS) ** -1 for f in f1s)
        return {
            "score": 0.3 * loc_f1 + 0.7 * damage_f1,
            "damage_f1": damage_f1,
            "localization_f1": loc_f1,
            "damage_f1_no_damage": f1s[0],
            "damage_f1_minor_damage": f1s[1],
            "damage_f1_major_damage": f1s[2],
            "damage_f1_destroyed": f1s[3],
        }


def export_official_format(out_dir: Path, index: int, pred: np.ndarray, target: np.ndarray) -> None:
    """Escribe una imagen con los nombres y valores que espera xview2_metrics.py oficial."""
    import cv2

    pred_dir, target_dir = out_dir / "predictions", out_dir / "targets"
    pred_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    name = f"test_{{}}_{index:05d}_{{}}.png"
    damage_target = np.where((target >= 1) & (target <= 4), target, 0)
    files = {
        pred_dir / name.format("localization", "prediction"): pred > 0,
        pred_dir / name.format("damage", "prediction"): pred,
        target_dir / name.format("localization", "target"): target > 0,
        target_dir / name.format("damage", "target"): damage_target,
    }
    for path, array in files.items():
        cv2.imwrite(str(path), array.astype(np.uint8))


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    from data_pipeline.dataset import PairDataset, discover_pairs
    from data_pipeline.splits import split_folds
    from evaluation_demo.evaluate import load_model

    parser = argparse.ArgumentParser(description="Puntuación xView2 de un checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path)
    parser.add_argument("--fold", type=int, help="usar solo el fold de validación indicado")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--export", type=Path, help="carpeta donde escribir los PNG en formato oficial")
    parser.add_argument("--out", type=Path, help="JSON de salida")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    samples = discover_pairs(args.images_dir, args.labels_dir)
    if args.fold is not None:
        samples = split_folds(samples, k=args.k, fold=args.fold)[1]
    if not samples:
        parser.error("No hay escenas para evaluar.")

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    loader = DataLoader(PairDataset(samples, n=None, mode="val"), batch_size=args.batch_size, shuffle=False)

    accumulator = XView2Accumulator()
    with torch.inference_mode():
        for images, masks in loader:
            predicted = model(images.to(device)).argmax(dim=1).cpu().numpy().astype(np.uint8)
            for pred, target in zip(predicted, masks.numpy().astype(np.uint8)):
                if args.export:
                    export_official_format(args.export, accumulator.images, pred, target)
                accumulator.update(pred, target)

    result = accumulator.score()
    print(f"Escenas evaluadas: {accumulator.images}")
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
