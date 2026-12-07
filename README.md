# Satellite Imagery Disaster Damage Assessment

Machine Learning project for assessing building damage from pre- and post-disaster satellite image pairs. The goal is to classify damage levels (no damage, minor, major, destroyed), aggregate results by grid cell, and produce prioritized affected-area maps.

## Documentation

The state-of-the-art report for the first project phase can be found at:

[`docs/state_of_art.md`](docs/state_of_art.md)

## Planned Scope

- Dataset: xBD / xView2
- Baseline: building-crop damage classification with a pretrained CNN
- Main model: pre/post image segmentation (U-Net or similar)
- Metrics: per-class F1 and IoU
- Output: damage map by grid cell, GeoJSON/CSV summary, and a simple demo

## Evaluación y demo

Las métricas de [IoU y F1 por clase](src/evaluation_demo/evaluate.py) ignoran los
píxeles con etiqueta `255`. Para evaluar un checkpoint sobre un conjunto xBD:

```bash
PYTHONPATH=src python -m evaluation_demo.evaluate \
  --checkpoint test_model.pth \
  --images-dir /ruta/a/xbd/images \
  --labels-dir /ruta/a/xbd/labels
```

Inicia la interfaz con predicciones aleatorias para probarla:

```bash
PYTHONPATH=src python -m evaluation_demo.app
```

Para usar un modelo entrenado, añade `--checkpoint test_model.pth`. La demo acepta
pares de imágenes RGB, ajusta su tamaño a un `N` seleccionable y muestra el mapa
de daños junto al área predicha por clase. Se requiere instalar las dependencias
del modelo definidas en [`src/models/requirements.txt`](src/models/requirements.txt)
para cargar checkpoints reales.
