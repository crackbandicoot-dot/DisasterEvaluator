"""Utilidades compartidas por las pruebas: escenas sintéticas en disco."""
import json

import cv2
import numpy as np

SIZE = 128  # imágenes sintéticas pequeñas para que las pruebas sean rápidas
SQUARE_WKT = "POLYGON ((30 30, 60 30, 60 60, 30 60, 30 30))"


def write_png(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def write_label(path, features):
    """Etiqueta xBD mínima con los `features` dados en `features.xy`."""
    path.write_text(json.dumps({"features": {"xy": features}, "metadata": {}}))
    return path


def write_scene(images_dir, labels_dir, scene, subtype="destroyed"):
    """Escena completa: dos PNG negros y dos JSON con un edificio cuadrado (daño en post)."""
    rgb = np.zeros((SIZE, SIZE, 3), np.uint8)
    write_png(images_dir / f"{scene}_pre_disaster.png", rgb)
    write_png(images_dir / f"{scene}_post_disaster.png", rgb)
    for moment, properties in (("pre", {}), ("post", {"subtype": subtype})):
        feature = {"properties": {"feature_type": "building", "uid": "u", **properties}, "wkt": SQUARE_WKT}
        write_label(labels_dir / f"{scene}_{moment}_disaster.json", [feature])
