"""Etiquetas xBD: lectura de polígonos WKT y mapeo de subtipos de daño a clases de máscara."""
import json
import logging
from pathlib import Path

import numpy as np

IGNORE_INDEX = 255  # píxeles que la pérdida y las métricas deben ignorar
BACKGROUND = 0  # no hay edificio
BUILDING_FEATURE = "building"

logger = logging.getLogger(__name__)

DAMAGE_CLASSES = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
}
MASK_VALUES = frozenset({BACKGROUND, *DAMAGE_CLASSES.values(), IGNORE_INDEX})  # todo valor posible en la máscara

_MIN_POLYGON_POINTS = 3


def damage_class(subtype: str | None) -> int:
    """Clase de máscara para un subtipo de daño. Lo desconocido (p. ej. `un-classified`) se ignora."""
    if subtype is None:
        return IGNORE_INDEX
    return DAMAGE_CLASSES.get(subtype, IGNORE_INDEX)


def parse_wkt_polygon(wkt: str) -> list[tuple[float, float]]:
    """Devuelve los puntos (x, y) del anillo exterior de un `POLYGON` WKT.

    Los huecos interiores y la coordenada Z se descartan. Cualquier otra geometría
    (`MULTIPOLYGON`, `POLYGON EMPTY`, texto mal formado) lanza `ValueError`.
    """
    text = wkt.strip()
    if not text.upper().startswith("POLYGON"):
        raise ValueError(f"WKT no soportado (solo POLYGON): {text[:60]!r}")

    start = text.find("((")
    end = text.find(")", start + 2) if start != -1 else -1
    if start == -1 or end == -1:
        raise ValueError(f"POLYGON mal formado: {text[:60]!r}")

    points = [_parse_point(pair, text) for pair in text[start + 2 : end].split(",")]
    if len(points) < _MIN_POLYGON_POINTS:
        raise ValueError(f"POLYGON con menos de {_MIN_POLYGON_POINTS} puntos: {text[:60]!r}")
    return points


def load_buildings(pre_label_path: Path, post_label_path: Path) -> list[tuple[np.ndarray, int]]:
    """Edificios de una escena xBD como (puntos `float32` `[P, 2]`, clase de máscara).

    Los puntos se guardan como arrays compactos: con listas de tuplas, el dataset completo
    ocupa ~220 MB y se copia entero a cada worker del `DataLoader`.

    La geometría sale de la etiqueta **pre** (la máscara se alinea con la imagen pre, como en
    el paper) y el daño de la etiqueta **post**, emparejados por `uid`. En xBD los polígonos
    post están desplazados respecto a los pre en muchas escenas. Un edificio sin pareja en post
    recibe `IGNORE_INDEX`. Las geometrías ilegibles se omiten con un aviso que nombra el archivo.
    """
    subtypes = {
        feature["properties"].get("uid"): feature["properties"].get("subtype")
        for feature in _read_building_features(post_label_path)
    }
    buildings = []
    for feature in _read_building_features(pre_label_path):
        try:
            points = parse_wkt_polygon(feature["wkt"])
        except (KeyError, ValueError) as error:
            logger.warning("Edificio omitido en %s: %s", pre_label_path.name, error)
            continue
        subtype = subtypes.get(feature["properties"].get("uid"))
        buildings.append((np.asarray(points, dtype=np.float32), damage_class(subtype)))
    return buildings


def _read_building_features(label_path: Path) -> list[dict]:
    if not label_path.is_file():
        raise FileNotFoundError(f"No existe la etiqueta: {label_path}")
    try:
        content = json.loads(label_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON inválido en {label_path}: {error}") from error
    features = content.get("features") if isinstance(content, dict) else None
    xy = features.get("xy") if isinstance(features, dict) else None
    if not isinstance(xy, list) or not all(isinstance(f, dict) for f in xy):
        raise ValueError(f"Etiqueta sin una lista features.xy válida: {label_path}")
    return [f for f in xy if f.get("properties", {}).get("feature_type") == BUILDING_FEATURE]


def _parse_point(pair: str, source: str) -> tuple[float, float]:
    parts = pair.split()
    try:
        return float(parts[0]), float(parts[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"Punto inválido {pair.strip()!r} en {source[:60]!r}") from error
