"""Transformaciones de pares pre/post y máscara.

Entrenamiento:
1. Desplazamiento pequeño **solo en post** (giro, traslación, escala). Enseña al modelo a tolerar
   la desalineación entre pre y post. La máscara no se toca: sigue alineada con pre.
2. Recorte de un lado `N / escala` y redimensionado a `N` (escala aleatoria), igual para las tres piezas.
3. Volteos y giro de 90°, igual para las tres piezas.

Validación: recorte centrado de `N` (o imagen completa), sin aleatoriedad.
"""
from collections.abc import Sequence

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SCALE_RANGE = (0.8, 1.2)  # escala aleatoria conjunta
POST_MAX_ROTATION_DEG = 3.0  # desplazamiento solo en post
POST_MAX_SHIFT_PX = 10
POST_SCALE_RANGE = (0.98, 1.02)


def jitter_post(post: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Giro, traslación y escala pequeños sobre la imagen post. Los bordes se rellenan por reflejo."""
    size = post.shape[0]
    angle = rng.uniform(-POST_MAX_ROTATION_DEG, POST_MAX_ROTATION_DEG)
    scale = rng.uniform(*POST_SCALE_RANGE)
    matrix = np.asarray(cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale), dtype=np.float64)
    matrix[:, 2] += rng.uniform(-POST_MAX_SHIFT_PX, POST_MAX_SHIFT_PX, size=2)
    return cv2.warpAffine(post, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def random_scaled_crop(
    arrays: Sequence[np.ndarray], out_size: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Recorte aleatorio de lado `out_size / escala`, redimensionado a `out_size`.

    El mismo recorte para todos los arrays. La máscara (2D, entera) usa vecino más cercano
    para no inventar clases; las imágenes, interpolación lineal.
    """
    size = arrays[0].shape[0]
    side = min(size, max(1, round(out_size / rng.uniform(*SCALE_RANGE))))
    top, left = (int(v) for v in rng.integers(0, size - side + 1, size=2))
    out = []
    for array in arrays:
        crop = array[top : top + side, left : left + side]
        if side != out_size:
            nearest = crop.ndim == 2
            crop = cv2.resize(
                crop, (out_size, out_size), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
            )
        out.append(crop)
    return out


def center_crop(arrays: Sequence[np.ndarray], out_size: int) -> list[np.ndarray]:
    """Recorte centrado de `out_size` x `out_size`, igual para todos los arrays (validación)."""
    start = (arrays[0].shape[0] - out_size) // 2
    return [a[start : start + out_size, start : start + out_size] for a in arrays]


def flip_rotate(arrays: Sequence[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Volteo horizontal, vertical y giro de 90°, con la misma decisión para todos los arrays."""
    flip_h, flip_v = rng.random() < 0.5, rng.random() < 0.5
    turns = int(rng.integers(0, 4))
    out = []
    for array in arrays:
        if flip_h:
            array = np.flip(array, axis=1)
        if flip_v:
            array = np.flip(array, axis=0)
        out.append(np.rot90(array, turns, axes=(0, 1)))
    return out


def to_model_input(pre: np.ndarray, post: np.ndarray) -> torch.Tensor:
    """Par RGB uint8 `[H, W, 3]` a tensor `[2, 3, H, W]` normalizado con ImageNet."""
    pair = np.stack([pre, post]).astype(np.float32) / 255.0
    pair = (pair - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(pair.transpose(0, 3, 1, 2)))
