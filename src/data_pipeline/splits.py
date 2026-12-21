"""División en k folds para validación cruzada.

Dentro de cada evento, las escenas se ordenan por daño y se reparten
por turnos entre los folds. Así cada fold recibe todos los eventos y una mezcla parecida de
daños. Es determinista: el mismo conjunto de escenas da siempre los mismos folds.

No se agrupa por evento (un evento entero en un fold): con 10 eventos muy desiguales, los folds
quedan desbalanceados y algunos casi sin daño menor.
"""
from collections import defaultdict
from collections.abc import Sequence

from data_pipeline.dataset import Sample
from data_pipeline.labels import DAMAGE_CLASSES

DAMAGED_CLASSES = tuple(c for subtype, c in DAMAGE_CLASSES.items() if subtype != "no-damage")  # (2, 3, 4)


def event_name(sample: Sample) -> str:
    """`socal-fire_00000647_pre_disaster.png` -> `socal-fire`."""
    return sample.pre_path.name.rsplit("_", 3)[0]


def _damage_key(sample: Sample) -> tuple:
    counts = [sum(1 for _, damage in sample.buildings if damage == c) for c in DAMAGED_CLASSES]
    return (*reversed(counts), len(sample.buildings), sample.pre_path.name)


def split_folds(samples: Sequence[Sample], k: int, fold: int) -> tuple[list[Sample], list[Sample]]:
    """(entrenamiento, validación) para el fold `fold` de `k`."""
    if k < 2:
        raise ValueError(f"k debe ser al menos 2, recibido {k}")
    if not 0 <= fold < k:
        raise ValueError(f"fold debe estar en [0, {k}), recibido {fold}")

    by_event = defaultdict(list)
    for sample in samples:
        by_event[event_name(sample)].append(sample)

    assignment = {}
    turn = 0  # se continúa entre eventos para que los folds tengan tamaños parecidos
    for event in sorted(by_event):
        for sample in sorted(by_event[event], key=_damage_key, reverse=True):
            assignment[sample.pre_path] = turn % k
            turn += 1

    ordered = sorted(samples, key=lambda s: s.pre_path.name)
    train = [s for s in ordered if assignment[s.pre_path] != fold]
    val = [s for s in ordered if assignment[s.pre_path] == fold]
    return train, val
