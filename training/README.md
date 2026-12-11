# Entrenamiento

## Flujo

`train_model` recibe un modelo y un `train_loader` que produce pares `(images, masks)` (también acepta un mapping con las claves `images` y `masks`). El loader entrega cada mini lote; si debe mezclar los ejemplos, se configura allí (`shuffle=True`), no dentro del entrenador.

El contrato es: imágenes `[B, 2, 3, N, N]`, logits `[B, 5, N, N]` y máscaras enteras `[B, N, N]`. Las máscaras usan IDs `0–4`; `255` marca píxeles que no participan en la pérdida.

Para cada lote, el entrenador valida y mueve los tensores al dispositivo, calcula logits, calcula la pérdida, ejecuta `backward()` y actualiza los parámetros. La validación corre en modo evaluación y sin gradientes. Con un loader de validación, se conserva y recarga el estado de la época con menor pérdida de validación; sin él, se guarda el estado de la última época. Al retornar, el modelo queda en modo evaluación.

## Qué se compara en la pérdida

La configuración predeterminada usa:

```text
loss_total = (ce_weight * loss_CE + dice_weight * loss_Dice)
             / (ce_weight + dice_weight)
```

Con los valores predeterminados (`0.5` y `0.5`), esto equivale a promediar ambos términos. Si se cambia la proporción, la normalización mantiene una escala comparable para la pérdida total.

Cada término devuelve un escalar para el mini lote completo; no se calcula un error separado por imagen para combinarlo después:

- **Cross Entropy ponderada** compara, píxel a píxel, la distribución de clases predicha con el ID entero esperado. Recibe logits directamente, sin `softmax` previo. PyTorch promedia el error de los píxeles válidos y ajusta ese promedio usando los pesos de las clases verdaderas.
- **Dice multiclase** aplica `softmax` internamente. Para cada clase presente en las máscaras válidas del mini lote, compara las probabilidades de esa clase con los píxeles que realmente pertenecen a ella. Cada clase define su propio conjunto de píxeles; los cálculos se agregan a través de las imágenes y posiciones espaciales del lote. La pérdida es uno menos el Dice medio. El fondo participa cuando está presente. Una clase ausente en las máscaras se omite de este promedio; Cross Entropy sigue penalizando predicciones equivocadas para esa clase.
- Los dos términos omiten píxeles `255`. En Dice, la máscara se aplica a las probabilidades y a los objetivos.

Así, la red obtiene un único número de pérdida por mini lote. Los coeficientes de `TrainingConfig` controlan la proporción de cada término; por defecto ambos aportan la mitad.

## Pesos de clase

Calcula los conteos por clase usando únicamente píxeles válidos del split de entrenamiento y pásalos a `class_weights_from_counts`. El valor predeterminado usa frecuencia inversa con potencia `0.5` y normaliza los pesos para que su promedio sea uno. Esto aumenta la contribución de las clases menos frecuentes sin aplicar la ponderación inversa completa. La función falla si una clase no aparece; en ese caso hay que decidir cómo representarla antes de entrenar. Nunca calcules estos pesos con etiquetas de validación o prueba.

```python
from training import TrainingConfig, class_weights_from_counts, train_model

weights = tuple(class_weights_from_counts(train_class_counts).tolist())
result = train_model(
    model,
    train_loader,
    validation_loader=validation_loader,
    config=TrainingConfig(
        class_weights=weights,
        epochs=30,
        learning_rate=1e-3,
        patience=5,
        min_delta=1e-4,
        checkpoint_path="checkpoints/best_model.pth",
    ),
)
```

La configuración predeterminada usa AdamW, `learning_rate=1e-3`, `weight_decay=0`, 20 épocas máximas, paciencia 5 y coeficientes CE/Dice de `0.5/0.5`. Son valores iniciales, no parámetros ya ajustados para el conjunto final.

## Responsabilidad de cada módulo

| Módulo | Responsabilidad |
| --- | --- |
| `config.py` | Hiperparámetros y estructuras de métricas/resultados. |
| `batches.py` | Interpretar, validar y mover los lotes; validar la forma de los logits. |
| `losses.py` | Conteos/pesos de clase, Cross Entropy, Dice y su combinación. |
| `epochs.py` | Ejecutar una época de entrenamiento o evaluación. |
| `checkpoints.py` | Guardar estados independientes y cargar pesos del modelo. |
| `train.py` | Coordinar épocas, validación, parada temprana y selección del checkpoint. |
| `test_train.py` | Modelo y datos sintéticos para comprobar el flujo sin Kaggle ni archivos externos. |

## Preparación de imágenes

El entrenador no cambia la escala ni normaliza las imágenes. El loader debe entregar los valores de entrada preparados. Para el encoder con pesos preentrenados de ImageNet, `docs/model_spec.md` especifica convertir RGB de `[0, 255]` a `[0, 1]` y normalizar con media `(0.485, 0.456, 0.406)` y desviación `(0.229, 0.224, 0.225)` en ambas fechas. Las transformaciones geométricas de las dos imágenes y la máscara deben estar sincronizadas; para redimensionar máscaras se usa vecino más cercano.

## Carga para inferencia

Cada checkpoint guarda `model_state_dict`, `optimizer_state_dict`, época, configuración y pérdida de validación cuando existe. Para inferencia, se instancia la arquitectura, se carga el estado del modelo y se llama `eval()`:

```python
from training import load_model_checkpoint

load_model_checkpoint(model, "checkpoints/best_model.pth", map_location="cpu")
model.eval()
```

`load_model_checkpoint` también acepta un `state_dict` simple. La prueba sintética se ejecuta desde la raíz del repositorio con `python -m training.test_train`.
