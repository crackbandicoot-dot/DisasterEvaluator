# Persona 1: Ingeniero de Datos 

## Cómo ejecutarlo

Desde la raíz del repositorio, con `numpy`, `opencv-python`, `torch` y `pytest` instalados:

```bash
# Todas las pruebas: sintéticas + integración con la muestra real (se salta si falta test_data/train)
python -m pytest data_pipeline/tests -q

# Solo la integración con la muestra real
python -m pytest data_pipeline/tests/test_real_sample.py -q

# Prueba independiente del plan: formas, valores, PNG y conteo de clases
python -m data_pipeline.check_loader test_data/train --n 512                                         # muestra (30 escenas)
python -m data_pipeline.check_loader <dataset>/train/images --labels <dataset>/train/labels --n 512  # dataset completo

# Lint (lee data_pipeline/ruff.toml)
ruff check data_pipeline
```

Los PNG de revisión se guardan en `data_pipeline/check_output/`, que no se sube a git.

Uso desde el código de Persona 3:

```python
from torch.utils.data import DataLoader
from data_pipeline.dataset import PairDataset, discover_pairs

from data_pipeline.splits import split_folds

samples = discover_pairs("train/images", "train/labels")
train, val = split_folds(samples, k=5, fold=0)  # como el paper: 5 folds estratificados
train_loader = DataLoader(PairDataset(train, n=512, mode="train"), batch_size=8, shuffle=True, num_workers=4)
val_loader = DataLoader(PairDataset(val, n=None, mode="val"), batch_size=2)  # imagen completa 1024
for imagenes, mascaras in train_loader:  # [B, 2, 3, N, N] float32, [B, N, N] int64
    ...
```

### API pública

| Nombre | Firma | Descripción |
|---|---|---|
| `labels.damage_class` | `(subtype: str \| None) -> int` | Clase de máscara para un subtipo de daño. Lo desconocido (p. ej. `un-classified`) se ignora. |
| `labels.parse_wkt_polygon` | `(wkt: str) -> list[tuple[float, float]]` | Devuelve los puntos (x, y) del anillo exterior de un `POLYGON` WKT. |
| `labels.load_buildings` | `(pre_label_path: Path, post_label_path: Path) -> list[tuple[ndarray, int]]` | Edificios de una escena xBD como (puntos `float32` `[P, 2]`, clase de máscara). |
| `dataset.Sample` | `(pre_path: Path, post_path: Path, buildings: tuple[tuple[ndarray, int], ...])` | Una escena: rutas de las imágenes pre y post y sus edificios (geometría pre, daño post). |
| `dataset.discover_pairs` | `(images_dir: Path, labels_dir: Path \| None = None) -> list[Sample]` | Escenas xBD completas, ordenadas por nombre. |
| `dataset.check_size` | `(n: int) -> None` | `N` debe ser potencia de 2 y no mayor que la imagen nativa. |
| `dataset.rasterize_mask` | `(buildings: Iterable[tuple[ndarray, int]], size: int) -> ndarray` | Pinta cada edificio con su clase. Los grandes primero, para que los pequeños queden encima. |
| `dataset.PairDataset` | `(samples: Sequence[Sample], n: int \| None, mode: str, seed: int \| None = None)` | Pares pre/post con su máscara. |
| `transforms.jitter_post` | `(post: ndarray, rng: Generator) -> ndarray` | Giro, traslación y escala pequeños sobre la imagen post. Los bordes se rellenan por reflejo. |
| `transforms.random_scaled_crop` | `(arrays: Sequence[ndarray], out_size: int, rng: Generator) -> list[ndarray]` | Recorte aleatorio de lado `out_size / escala`, redimensionado a `out_size`. |
| `transforms.center_crop` | `(arrays: Sequence[ndarray], out_size: int) -> list[ndarray]` | Recorte centrado de `out_size` x `out_size`, igual para todos los arrays (validación). |
| `transforms.flip_rotate` | `(arrays: Sequence[ndarray], rng: Generator) -> list[ndarray]` | Volteo horizontal, vertical y giro de 90°, con la misma decisión para todos los arrays. |
| `transforms.to_model_input` | `(pre: ndarray, post: ndarray) -> torch.Tensor` | Par RGB uint8 `[H, W, 3]` a tensor `[2, 3, H, W]` normalizado con ImageNet. |
| `splits.event_name` | `(sample: Sample) -> str` | `socal-fire_00000647_pre_disaster.png` -> `socal-fire`. |
| `splits.split_folds` | `(samples: Sequence[Sample], k: int, fold: int) -> tuple[list[Sample], list[Sample]]` | (entrenamiento, validación) para el fold `fold` de `k`. |

### `python -m data_pipeline.check_loader`

| Argumento | Por defecto | Descripción |
|---|---|---|
| `images` | (obligatorio) | Carpeta con las imágenes (y etiquetas, si es plana) |
| `--labels` | la misma que `images` | Carpeta de etiquetas, si está separada |
| `--n` | `512` | Lado del recorte (potencia de 2) |
| `--out` | `data_pipeline/check_output` | Carpeta de los PNG de revisión |

### Constantes de máscara (`labels.py`)

Única fuente de los valores de clase: `splits.py` y `check_loader.py` los importan de aquí.

| Constante | Valor | Uso |
|---|---|---|
| `BACKGROUND` | `0` | Píxel sin edificio |
| `DAMAGE_CLASSES` | `{"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4}` | Subtipo xBD a clase de máscara |
| `IGNORE_INDEX` | `255` | `un-classified` o sin pareja en post; `ignore_index` de la pérdida y excluido de las métricas |
| `MASK_VALUES` | `{0, 1, 2, 3, 4, 255}` | Todo valor posible en la máscara |

### Constantes de aumento (`transforms.py`)

| Constante | Valor | Origen |
|---|---|---|
| `SCALE_RANGE` | `(0.8, 1.2)` | Paper §4.2, escala conjunta |
| `POST_MAX_ROTATION_DEG` | `3.0` | Paper §4.2, solo post |
| `POST_MAX_SHIFT_PX` | `10` | Paper §4.2, solo post |
| `POST_SCALE_RANGE` | `(0.98, 1.02)` | Paper §4.2, solo post |

<!-- END AUTO-GENERATED -->

## Notas para el equipo

- **Máscara:** `255` significa "ignorar" (edificios `un-classified`). La pérdida usa `ignore_index=255` y las métricas excluyen esos píxeles.
- **Entrada del modelo:** las imágenes llegan normalizadas con ImageNet (aprox. −2 a 2,6), no en `[0, 1]`. El modelo no debe volver a normalizarlas.
- **Entrenamiento:** no pasar `seed=` a `PairDataset`. Es solo para pruebas: con `seed`, cada imagen recibe el mismo aumento en todas las épocas.
- **Kaggle `test/`:** no tiene etiquetas. Sirve para la demo, no para métricas; las métricas se calculan sobre el fold de validación.
- **Muestra `test_data/`:** necesita los `*_pre_disaster.json` (ver [Muestra local](#muestra-local-test_datatrain)).

## Límites de jurisdicción

- Se escribe en `data_pipeline/` y `docs/data_pipeline/`. Cualquier cambio fuera de esas carpetas requiere una justificación y confirmación previa.
- No se modifican otras carpetas del proyecto (`models/`, `training/`, `evaluation_demo/`), ni los documentos principales de `docs/` ni el `README.md` raíz.
- La pérdida, el modelo y el entrenamiento pertenecen a otras personas; aquí solo se informa sobre el desbalance de clases.
- Nada se sube directamente a `main`.
