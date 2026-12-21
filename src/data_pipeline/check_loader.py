"""Prueba independiente de Persona 1 con datos reales.

Comprueba formas y valores de los lotes, guarda PNG de la máscara sobre la imagen post
y reporta el conteo de clases para Persona 3.

Uso:
    python -m data_pipeline.check_loader test_data/train --n 512
    python -m data_pipeline.check_loader <dataset>/train/images --labels <dataset>/train/labels
"""
import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline.dataset import MAX_SIZE, PairDataset, Sample, discover_pairs, rasterize_mask
from data_pipeline.labels import IGNORE_INDEX, MASK_VALUES
from data_pipeline.transforms import IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger("check_loader")

BATCH_SIZE = 4
OVERLAY_ALPHA = 0.5
REQUIRED_FILES = (
    "<escena>_pre_disaster.png y <escena>_post_disaster.png (imágenes) "
    "y <escena>_pre_disaster.json y <escena>_post_disaster.json (etiquetas)"
)
CLASS_NAMES = {0: "fondo", 1: "sin daño", 2: "daño menor", 3: "daño mayor", 4: "destruido", IGNORE_INDEX: "ignorar"}
CLASS_COLORS_RGB = {1: (0, 200, 0), 2: (255, 220, 0), 3: (255, 120, 0), 4: (220, 0, 0), IGNORE_INDEX: (160, 160, 160)}


def check_batch(images: torch.Tensor, masks: torch.Tensor, n: int) -> None:
    batch = images.shape[0]
    if tuple(images.shape) != (batch, 2, 3, n, n):
        raise ValueError(f"imagenes.shape {tuple(images.shape)} != [B, 2, 3, {n}, {n}]")
    if tuple(masks.shape) != (batch, n, n):
        raise ValueError(f"mascaras.shape {tuple(masks.shape)} != [B, {n}, {n}]")
    unexpected = set(masks.unique().tolist()) - MASK_VALUES
    if unexpected:
        raise ValueError(f"Valores de máscara no permitidos: {sorted(unexpected)}")


def overlay(images: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Máscara coloreada sobre la imagen pre (izquierda) y post (derecha), en BGR para cv2.imwrite.

    La máscara sigue la geometría pre, así que en la imagen pre debe encajar exacto.
    """
    values = mask.numpy()
    panels = []
    for image in images:
        rgb = image.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        colored = rgb.copy()
        for damage, color in CLASS_COLORS_RGB.items():
            colored[values == damage] = color
        panels.append(cv2.addWeighted(rgb, 1 - OVERLAY_ALPHA, colored, OVERLAY_ALPHA, 0))
    return cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR)


def report_class_counts(samples: Sequence[Sample]) -> None:
    """Píxeles y edificios por clase sobre las imágenes completas."""
    pixels = np.zeros(256, dtype=np.int64)
    buildings = np.zeros(256, dtype=np.int64)
    for sample in samples:
        pixels += np.bincount(rasterize_mask(sample.buildings, MAX_SIZE).ravel(), minlength=256)
        for _, damage in sample.buildings:
            buildings[damage] += 1
    total = pixels.sum()
    logger.info("Conteo de clases (%d escenas):", len(samples))
    for damage, name in CLASS_NAMES.items():
        logger.info(
            "  %3d %-11s píxeles %11d (%6.2f%%)  edificios %6d",
            damage, name, pixels[damage], 100 * pixels[damage] / total, buildings[damage],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, help="carpeta con las imágenes (y etiquetas, si es plana)")
    parser.add_argument("--labels", type=Path, default=None, help="carpeta de etiquetas, si está separada")
    parser.add_argument("--n", type=int, default=512, help="lado del recorte (potencia de 2)")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "check_output", help="carpeta de los PNG de revisión"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    samples = discover_pairs(args.images, args.labels)
    if not samples:
        raise SystemExit(
            f"No se encontraron escenas completas en {args.images}. Cada escena necesita {REQUIRED_FILES}. "
            "Los avisos de arriba dicen qué falta en cada una."
        )
    loader = DataLoader(PairDataset(samples, n=args.n, mode="train", seed=0), batch_size=BATCH_SIZE)

    args.out.mkdir(parents=True, exist_ok=True)
    for index, (images, masks) in enumerate(loader):
        check_batch(images, masks, args.n)
        if index == 0:
            logger.info("imagenes.shape = %s  mascaras.shape = %s", list(images.shape), list(masks.shape))
            for i in range(images.shape[0]):
                cv2.imwrite(str(args.out / f"overlay_{i}.png"), overlay(images[i], masks[i]))
    logger.info("OK: %d escenas, formas y valores correctos. PNG en %s", len(samples), args.out)
    report_class_counts(samples)


if __name__ == "__main__":
    main()
