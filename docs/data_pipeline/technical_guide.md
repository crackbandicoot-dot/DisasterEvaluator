# Persona 1: Ingeniero de Datos. Investigación, estado del arte y diseño

**Rama:** `rama-datos`
**Documento de referencia:** [implementation_plan.es.md](../implementation_plan.es.md), sección "Persona 1"
**Bibliografia principal:** Khvedchenya & Gabruseva, *Fully convolutional Siamese neural networks for buildings damage assessment from satellite images* ([arXiv:2111.00508](https://arxiv.org/abs/2111.00508), NeurIPS 2021 workshop)
**Estado:** implementado en `data_pipeline/` (fases 1 a 6). 


## Resumen

- **Máscara alineada con la imagen pre:** geometría del JSON pre y daño del JSON post, emparejados por `uid`. En xBD los polígonos post están desplazados en un tercio de los edificios.
- **Enhancements:** recorte con escala aleatoria, volteos y giros iguales en las tres piezas, más un pequeño desplazamiento solo en post .
- **Validación en 5 folds** estratificados por evento y daño.
- **Desbalance fuerte:** 94 % de fondo y menos del 0,7 % por clase de daño. Lo resuelve la pérdida de Persona 3 (sección 7).
- **Probado** con datos sintéticos, con la muestra `test_data/train` y con las 2 799 escenas reales (sección 6).

---

## 1. Alcance

Entregar un `DataLoader` que:

1. Lea pares de imágenes *pre* y *post* desastre y sus etiquetas de edificios.
2. Rasterice los polígonos de daño en una máscara.
3. Devuelva tuplas `(imagenes, mascaras)` con la forma acordada en el contrato:

| Tensor | Forma | Tipo | Valores |
|---|---|---|---|
| `imagenes` | `[B, 2, 3, N, N]` | `float32` | canal 0 = pre, canal 1 = post, RGB, normalizado con ImageNet |
| `mascaras` | `[B, N, N]` | `int64` | `0` fondo, `1` sin daño, `2` daño menor, `3` daño mayor, `4` destruido, `255` ignorar |

`N` es potencia de 2 y nunca se escribe fijo en el código. Se recibe como parámetro.

Fuera de nuestro alcance: la función de pérdida, los pesos por clase, el modelo y el entrenamiento (Personas 2 y 3). Nuestro trabajo es informarles sobre el desbalance de clases.

---

## 2. Lo que dice el paper y qué tomamos

| Tema del paper | Decisión para nuestra parte | Motivo |
|---|---|---|
| Entrada: 2 imágenes del mismo lugar, antes y después | Tensor `[B, 2, 3, N, N]` | Es lo que necesita la arquitectura siamesa (Persona 2). |
| Máscara alineada con la imagen **pre** | Geometría del JSON pre, daño del JSON post, emparejados por `uid` | El paper define la salida como un mapa sobre el "pre". Los polígonos post están desplazados (sección 3). |
| Entrenar con recortes de 512 px y validar con 1024 px completos | `N` configurable. Entrenamiento: recorte aleatorio de `N`. Validación: imagen completa | Reduce memoria y da variedad de recortes. Validar a resolución completa evita sesgos. |
| Aumentos espaciales iguales en pre y post (§4.2): recorte 512, escala aleatoria 80–120 %, volteo horizontal, giro de 90°, transposición, *grid shuffle*, *mask dropout* | **Implementado:** recorte, escala aleatoria 80–120 %, volteo horizontal y vertical, giro de 90° (juntos cubren la transposición). **Descartado:** *grid shuffle*, *mask dropout* (ver sección 4). | Sin aplicarlos igual a las tres piezas, imagen y máscara dejan de coincidir. |
| Aumento espacial **solo en post** (§4.2): giro hasta 3°, desplazamiento ±10 px, escala ±2 % | **Implementado** (`transforms.jitter_post`). | El Apéndice A dice que los aumentos fueron críticos "especialmente para los pares con desplazamiento significativo entre pre y post", que es justo lo que medimos en la sección 3. |
| Aumentos de color independientes en pre y post (§4.2) | **No implementado.** Fase 7, opcional. | Tabla 2: sin aumentos 0.7559, solo color 0.7558, espaciales + color 0.7690. El color solo no aporta; lo que importa es lo espacial. |
| Validación en 5 folds con **estratificación multietiqueta** por cantidad de edificios de cada nivel de daño, por imagen y evento (Apéndice B). Agrupar por evento (*group K-fold*) aparece solo como alternativa. | **Implementado** en `splits.py`: estratificación por evento y daño, en versión simple (ver sección 4). | El estado del arte (no el paper) muestra que los modelos degradan en eventos no vistos, lo que favorecería agrupar por evento; se descartó por el desbalance entre eventos (sección 4). |
| Encoders preentrenados en ImageNet (§5.3) | Normalización ImageNet en el loader | El paper no menciona la normalización; es una decisión nuestra que se deduce del preentrenamiento. |
| CE ponderada: peso 1.0 a "sin edificio" y "sin daño", 3.0 a menor, mayor y destruido (§5.2) | Fuera de nuestro alcance (Persona 3) | Se le pasa a Persona 3 junto con el conteo de clases. |
| El paper no trata los edificios `un-classified` | `255` (ignorar), decisión del equipo del 2026-11-27 | — |


---

## 3. Estructura de datos y etiquetas

- Cada escena tiene dos imágenes PNG RGB de 1024×1024 (`<escena>_pre_disaster.png`, `<escena>_post_disaster.png`) y dos etiquetas JSON (`<escena>_pre_disaster.json`, `<escena>_post_disaster.json`).
- Cada JSON tiene `features.xy`: una lista de edificios con `properties.feature_type` (`building`), `properties.uid`, `properties.subtype` (solo en post) y `wkt`, un polígono en coordenadas de píxel (`POLYGON ((x y, ...))`). 
- Todas las geometrías son `POLYGON`. Pre y post tienen siempre el mismo conjunto de `uid`.
- **Los polígonos post están desplazados respecto a los pre.** En 2 126 de 2 799 escenas, 57 920 de 162 787 edificios se mueven más de 1 px (hasta 321 px), porque cada etiqueta se alinea con su propia imagen. Por eso la máscara usa **la geometría pre y el daño post**, emparejados por `uid`. Usar solo el JSON post desplazaría un tercio de los edificios respecto a la imagen pre.


Mapeo (`un-classified` → `255`, decidido por el equipo el 2026-11-27):

| Subtipo xBD | Clase de máscara |
|---|---|
| (no hay edificio) | 0 |
| `no-damage` | 1 |
| `minor-damage` | 2 |
| `major-damage` | 3 |
| `destroyed` | 4 |
| `un-classified` o sin subtipo válido | 255 |

---

## 4. Diseño

Dependencias: `numpy`, `opencv-python` (o `opencv-python-headless`), `torch` y `pytest`.

```
data_pipeline/
  labels.py         # leer JSON pre/post, parsear WKT, mapear subtipos a clases
  dataset.py        # descubrir escenas, rasterizar la máscara, PairDataset
  transforms.py     # aumentos del paper y normalización ImageNet
  splits.py         # k folds estratificados por evento y daño
  check_loader.py   # prueba independiente con datos reales (formas, valores, PNG, conteos)
  ruff.toml         # configuración del linter (línea de 120, Python 3.10)
  tests/            # pruebas sintéticas (helpers.py: escenas de prueba) e integración con test_data/ (test_real_sample.py)
```

Flujo por muestra:

1. **Descubrir** (`discover_pairs`). Por cada `<escena>_post_disaster.json`, exigir el JSON pre y las dos imágenes. Si falta algo, aviso con el nombre de la escena; nunca se omite en silencio.
2. **Parsear** (`load_buildings`). Geometría del JSON pre, daño del JSON post, emparejados por `uid`. Solo `POLYGON`; lo demás se omite con aviso.
3. **Rasterizar** (`rasterize_mask`). Máscara `uint8` de 1024×1024 a cero; cada polígono con `cv2.fillPoly`, de mayor a menor área para que los edificios pequeños queden encima.
4. **Entrenamiento** (`transforms.py`, en este orden):
   1. Desplazamiento **solo en post**: giro ≤ 3°, traslación ±10 px, escala ±2 %. La máscara no cambia.
   2. Recorte aleatorio de lado `N / escala`, con escala en 80–120 %, redimensionado a `N`. La máscara usa vecino más cercano para no inventar clases.
   3. Volteo horizontal, vertical y giro de 90°, igual para las tres piezas.
5. **Validación.** Recorte centrado de `N`, o la imagen completa con `n=None`, que es como valida el paper.
6. **Convertir.** `float32` en [0,1], normalización ImageNet, pre y post apilados en `[2, 3, N, N]`. Máscara `int64`.

Interfaz pública:

```python
samples = discover_pairs(images_dir, labels_dir=None)          # list[Sample]
train, val = split_folds(samples, k=5, fold=0)                 # data_pipeline.splits
PairDataset(train, n=512, mode="train")                        # [2, 3, N, N], [N, N]
PairDataset(val, n=None, mode="val")                           # imagen completa 1024
```

Un `DataLoader` estándar apila las muestras en `[B, 2, 3, N, N]` y `[B, N, N]`; no hace falta un collate propio. Cada muestra de entrenamiento usa un generador aleatorio nuevo, así que varios `num_workers` no repiten aumentos.

Validación de entrada: `n` debe ser potencia de 2 y `<= 1024`; si no, `ValueError` con el valor recibido.


### Debate de diseño

| Opción | Decisión | Por qué |
|---|---|---|
| Folds agrupados por evento | Rechazada | 10 eventos muy desiguales (`socal-fire` es el 29 % de las escenas; el daño menor se concentra en 3 huracanes). Los folds quedarían desbalanceados y la F1 del daño menor sería ruido. |
| Folds estratificados por evento y daño (paper, Apéndice B) | **Adoptada**, en versión simple | Dentro de cada evento se ordena por daño y se reparte por turnos. Resultado: 5 folds de 559–560 escenas, los 10 eventos en cada uno, y 2 519–3 594 edificios con daño menor por fold. Sin dependencias nuevas. |
| Desplazamiento solo en post | **Adoptada** | Es la respuesta del paper a la desalineación pre/post, que medimos en un tercio de los edificios. |
| Escala aleatoria 80–120 % | **Adoptada** | Del paper. Coste: un redimensionado. |
| *Grid shuffle* y *mask dropout* | Rechazada | El paper no los mide por separado, y la Tabla 2 muestra que los aumentos "fuertes" no superan a los "medios". |
| Aumentos de color | Pospuesta | Tabla 2: el color solo no aporta (0.7558 frente a 0.7559). |
| Forzar recortes con edificios | Rechazada por ahora | El 34 % de los recortes de 512 no tiene edificios, y la mitad de eso viene de escenas vacías (18 %). El paper no lo corrige, la localización vale el 30 % de la métrica y la guía del proyecto pide ejemplos negativos. Si Persona 3 ve que entrena lento, se puede revisar. |
| Marcar con `255` los píxeles de edificio bajo zonas sin datos | Rechazada | Afecta al 0,068 % de los píxeles de edificio. No compensa el código extra. Se revisa si Persona 4 ve errores concentrados en esas zonas. |
| Albumentations, como el paper | Rechazada | Añade una dependencia para 4 transformaciones que en OpenCV ocupan unas 60 líneas. |

---

## 5. Pruebas

Dos niveles:

**Sin datos reales** (66 pruebas; con las de integración, 71 y cobertura 99 %; `ruff`, `mypy` y `bandit` sin avisos):
- WKT: parseo, anillo exterior, rechazo de geometrías no soportadas o mal formadas.
- Etiquetas: geometría pre con daño post por `uid`, `un-classified` y edificios sin pareja a `255`, puntos como arrays `float32`, JSON corrupto o con forma inesperada (`ValueError` con el nombre del archivo).
- Máscara: clase dentro, cero fuera, edificios pequeños encima.
- Dataset: formas y tipos del contrato, valores permitidos, máscara alineada con pre tras los aumentos, post con desplazamiento propio, escala variable, validación determinista, `N` mayor que la imagen rechazado en ambos modos.
- Folds: partición disjunta y completa, todos los eventos y daños en cada fold, determinismo.
- `check_loader`: ejecución completa, PNG generados, errores de forma y valor, mensaje que nombra los cuatro archivos necesarios si no hay escenas completas.

**Con la muestra real** (`tests/test_real_sample.py`, 5 pruebas; se saltan si falta `test_data/train`). 
- Todas las escenas de la muestra se cargan sin avisos.
- Las cuatro clases de daño llegan a los edificios (el emparejamiento por `uid` funciona con datos reales).
- Todos los lotes de entrenamiento cumplen el contrato; validación sin `n` devuelve la imagen completa de 1024.
- Los folds son una partición de la muestra.


Comandos: `python -m pytest data_pipeline/tests -q` (todo) y `python -m pytest data_pipeline/tests/test_real_sample.py -q` (solo la muestra real).

---

## 6. Riesgos

| Riesgo (estado al 2026-12-01) | Probabilidad | Mitigación |
|---|---|---|
| Desbalance extremo: 94 % fondo; daño menor, mayor y destruido < 0,7 % cada uno | Alta | Conteos entregados a Persona 3. El paper usa CE con peso 3.0 para las tres clases de daño. |
| Fuga entre entrenamiento y validación | Baja | `split_folds` es una partición disjunta y determinista. |
| Validación optimista en eventos nuevos (los folds comparten eventos) | Media | Es la elección del paper. Para medir la generalización, Persona 4 puede evaluar dejando fuera un evento entero. |
| Muestras de `test_data/` sin JSON pre en otras máquinas | Media | El loader avisa por escena y `check_loader` dice qué archivos faltan. Comando para completarlas en el README. |
| Desalineación pre/post | Alta | Máscara con geometría pre y desplazamiento solo en post durante el entrenamiento. |

---

## 7. Pendientes

1. **Dependencias:** `requirements.txt` es de Persona 5. Hay que pedirle que añada `numpy`, `opencv-python`, `torch` y `pytest`.
2. Las etiqutas en los datasets de prueba eran JSON, no eran GeoJSON. El plan dice "GeoJSON"; conviene definirlo y corregirlo en el equipo. Considerar soportar ambas opciones.
3. **Folds con Persona 3:** confirmar si usará `split_folds` y si quiere `k=5` como el paper.
