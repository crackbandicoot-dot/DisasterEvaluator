"""Dataset de pares pre/post: descubrimiento de escenas, rasterizado de máscaras y `PairDataset`.

Cada muestra devuelve `(imagenes, mascara)` con formas `[2, 3, N, N]` (float32) y `[N, N]` (int64).
Un `DataLoader` estándar las apila en `[B, 2, 3, N, N]` y `[B, N, N]`.
"""
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data_pipeline.labels import load_buildings
from data_pipeline.transforms import center_crop, flip_rotate, jitter_post, random_scaled_crop, to_model_input

logger = logging.getLogger(__name__)
LABEL_SUFFIX = "_post_disaster.json"

MAX_SIZE = 1024  # tamaño nativo de las imágenes xBD
MODES = ("train", "val")

Building = tuple[np.ndarray, int]  # (puntos float32 [P, 2], clase de máscara)


@dataclass(frozen=True)
class Sample:
    """Una escena: rutas de las imágenes pre y post y sus edificios (geometría pre, daño post)."""

    pre_path: Path
    post_path: Path
    buildings: tuple[Building, ...]


def discover_pairs(images_dir: Path, labels_dir: Path | None = None) -> list[Sample]:
    """Escenas xBD completas, ordenadas por nombre.

    Cada etiqueta `<escena>_post_disaster.json` se empareja con `<escena>_pre_disaster.json`
    y con las imágenes `<escena>_pre_disaster.png` y `<escena>_post_disaster.png`. Sirve para
    una carpeta plana o para `images/` y `labels/` separadas. Las escenas incompletas se
    omiten con un aviso.
    """
    images_dir = Path(images_dir)
    labels_dir = images_dir if labels_dir is None else Path(labels_dir)
    for folder in (images_dir, labels_dir):
        if not folder.is_dir():
            raise FileNotFoundError(f"No existe la carpeta: {folder}")

    samples = []
    for post_label in sorted(labels_dir.glob(f"*{LABEL_SUFFIX}")):
        scene = post_label.name.removesuffix(LABEL_SUFFIX)
        pre_label = labels_dir / f"{scene}_pre_disaster.json"
        pre = images_dir / f"{scene}_pre_disaster.png"
        post = images_dir / f"{scene}_post_disaster.png"
        missing = [p.name for p in (pre_label, pre, post) if not p.is_file()]
        if missing:
            logger.warning("Escena %s omitida: faltan %s", scene, ", ".join(missing))
            continue
        buildings = tuple(load_buildings(pre_label, post_label))
        samples.append(Sample(pre_path=pre, post_path=post, buildings=buildings))
    return samples


def check_size(n: int) -> None:
    """`N` debe ser potencia de 2 y no mayor que la imagen nativa."""
    if n < 1 or n & (n - 1) or n > MAX_SIZE:
        raise ValueError(f"N debe ser potencia de 2 y <= {MAX_SIZE}, recibido {n}")


def rasterize_mask(buildings: Iterable[Building], size: int) -> np.ndarray:
    """Pinta cada edificio con su clase. Los grandes primero, para que los pequeños queden encima."""
    mask = np.zeros((size, size), dtype=np.uint8)
    by_area = sorted(buildings, key=lambda b: _area(b[0]), reverse=True)
    for points, damage in by_area:
        polygon = np.round(np.asarray(points)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [polygon], int(damage))
    return mask


def _area(points: np.ndarray) -> float:
    return cv2.contourArea(np.asarray(points, dtype=np.float32))


def _read_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"No existe la imagen: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class PairDataset(Dataset):
    """Pares pre/post con su máscara.

    `mode="train"`: aumentos del paper (ver `transforms.py`) y salida de `n` x `n`.
    `mode="val"`: recorte centrado de `n`, sin aumento. Con `n=None` devuelve la imagen completa,
    que es como valida el paper.
    `seed` es solo para pruebas: fija el aumento de cada índice, que se repite igual en todas las
    épocas. Para entrenar, dejar `seed=None`: cada lectura usa un generador nuevo, así que ni las
    épocas ni los workers del `DataLoader` repiten aumentos.
    """

    def __init__(self, samples: Sequence[Sample], n: int | None, mode: str, seed: int | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode debe ser uno de {MODES}, recibido {mode!r}")
        if n is not None:
            check_size(n)
        self.samples = list(samples)
        self.n = n
        self.mode = mode
        self.seed = seed

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        pre, post = _read_rgb(sample.pre_path), _read_rgb(sample.post_path)
        if pre.shape != post.shape or pre.shape[0] != pre.shape[1]:
            raise ValueError(f"Imágenes no cuadradas o de distinto tamaño: {sample.pre_path.name}")
        mask = rasterize_mask(sample.buildings, pre.shape[0])

        out_size = pre.shape[0] if self.n is None else self.n
        if out_size > pre.shape[0]:
            raise ValueError(f"N={out_size} es mayor que la imagen ({pre.shape[0]} px): {sample.pre_path.name}")
        if self.mode == "train":
            rng = np.random.default_rng(None if self.seed is None else (self.seed, idx))
            post = jitter_post(post, rng)
            pre, post, mask = random_scaled_crop([pre, post, mask], out_size, rng)
            pre, post, mask = flip_rotate([pre, post, mask], rng)
        else:
            pre, post, mask = center_crop([pre, post, mask], out_size)

        return to_model_input(pre, post), torch.from_numpy(np.ascontiguousarray(mask)).long()
