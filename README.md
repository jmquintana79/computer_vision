# Computer Vision

Aprendizaje práctico de computer vision con deep learning y PyTorch: un caso por capítulo, de menor
a mayor complejidad, con código, documentación y dashboards de resultados.

- **Guía:** [docs/guide/index.md](docs/guide/index.md) (también como web con `invoke docs.serve`).
- **Referencia del código (API):** generada en `docs/api/` con `invoke docs.api`.

## Introducción teórica

### Hilo común

Casi todo se construye sobre una red troncal (*backbone*) que extrae características de la imagen,
primero CNN (ResNet) y ahora también ViT. Encima de ella se añade una "cabeza" según la tarea:
clasificar, regresar cajas, segmentar píxeles o generar. Por eso, dominar bien la clasificación con
PyTorch (nivel 1) y el *transfer learning* es la base de todo lo demás.

### Aplicaciones de computer vision

De menor a mayor complejidad. Una aclaración: decir si una imagen es un perro o un gato, o qué número
aparece, se llama **clasificación**. **Detección** significa además encontrar dónde está cada
objeto, y es un paso más difícil.

#### 1. Clasificación de imágenes
Asignar una etiqueta a toda la imagen: "perro" o "gato", el dígito 0–9, "coche" o "camión".
- **Tecnología:** redes convolucionales (CNN) con capas de convolución y pooling. Las arquitecturas clásicas son LeNet, VGG y ResNet. El punto de partida típico es el *transfer learning*: ajustar a tu problema (*fine-tuning*) un modelo ya entrenado con ImageNet. Más adelante llegan los Vision Transformers (ViT).
- **Aplicaciones:** reconocer dígitos escritos a mano (MNIST), control de calidad (pieza correcta o defectuosa), clasificar especies, diagnóstico básico con imágenes médicas.

#### 2. Clasificación multietiqueta y de grano fino
Varias etiquetas a la vez ("perro", "césped", "pelota"), o distinguir clases muy parecidas, como razas de perro o modelos de coche.
- **Tecnología:** la misma CNN o ViT, con salida sigmoide y pérdida BCE para multietiqueta. Para grano fino se usan mecanismos de atención y mucha aumentación de datos (*data augmentation*).
- **Aplicaciones:** etiquetado automático de fotos, catálogos de producto, identificar plantas o aves.

#### 3. Localización de un objeto
Clasificar el objeto principal y dibujar su caja (*bounding box*).
- **Tecnología:** una CNN con dos cabezas: una de clasificación y otra de regresión para las 4 coordenadas de la caja. Aquí aparece la métrica IoU (solapamiento entre cajas).
- **Aplicaciones:** localizar la matrícula de un coche, la cara principal de una foto o un producto en un fondo limpio.

#### 4. Detección de objetos
Encontrar **todos** los objetos de varias clases, cada uno con su caja: coches, peatones, semáforos.
- **Tecnología:**
  - Detectores de dos etapas como Faster R-CNN, y de una etapa como YOLO, SSD y RetinaNet.
  - Conceptos clave: *anchors*, *non-maximum suppression* (NMS) y la métrica mAP.
  - La versión con transformers es DETR.
- **Aplicaciones:** conducción asistida, contar personas o vehículos, vigilancia, tiendas (estanterías vacías), drones.

#### 5. Segmentación semántica
Clasificar **cada píxel**: carretera, acera, cielo, persona.
- **Tecnología:** arquitecturas codificador-decodificador como FCN, **U-Net** y DeepLab (convoluciones dilatadas).
- **Aplicaciones:** imagen médica (tumores, órganos), conducción autónoma (zona circulable), imágenes de satélite (cultivos, edificios).

#### 6. Segmentación de instancias y panóptica
Separar cada objeto individual píxel a píxel: no solo "personas", sino persona 1, persona 2...
- **Tecnología:** Mask R-CNN y Mask2Former. Para segmentar cualquier cosa sin entrenar (*zero-shot*), SAM (Segment Anything).
- **Aplicaciones:** robots que cogen objetos, contar células, edición de fotos (recortar objetos), agricultura (contar frutos).

#### 7. Estimación de pose y puntos clave
Localizar puntos concretos: articulaciones del cuerpo, puntos de la cara, esquinas de un objeto.
- **Tecnología:** redes que predicen mapas de calor (*heatmaps*) por punto, como HRNet y OpenPose. También YOLO-Pose.
- **Aplicaciones:** análisis deportivo, apps de fitness, filtros de realidad aumentada, captura de movimiento.

#### 8. Reconocimiento de texto (OCR)
Detectar y leer texto en imágenes: documentos, carteles, matrículas.
- **Tecnología:** primero un detector de texto (EAST, DBNet) y luego un reconocedor de secuencias (CRNN con pérdida CTC). Los modelos modernos de transformers son TrOCR y Donut.
- **Aplicaciones:** lectura de matrículas, digitalizar facturas y documentos, traducción en tiempo real con la cámara.

#### 9. Reconocimiento facial y búsqueda por similitud
No se clasifica en clases fijas: se aprende un *embedding*, un vector que representa la imagen, y se comparan distancias entre vectores.
- **Tecnología:** *metric learning* con redes siamesas, *triplet loss* y ArcFace. También aprendizaje autosupervisado (SimCLR, DINO) y CLIP para buscar imágenes.
- **Aplicaciones:** desbloqueo facial, re-identificar personas entre cámaras, buscar productos parecidos a partir de una foto.

#### 10. Vídeo: seguimiento y reconocimiento de acciones
Añadir la dimensión temporal: seguir objetos fotograma a fotograma o reconocer qué está pasando.
- **Tecnología:**
  - Seguimiento: *tracking-by-detection*, es decir, un detector más un algoritmo que asocia detecciones entre fotogramas (SORT, DeepSORT, ByteTrack).
  - Acciones: CNN 3D (C3D, I3D) y transformers de vídeo (TimeSformer, VideoMAE).
- **Aplicaciones:** análisis de tráfico, estadísticas deportivas, detección de caídas, videovigilancia.

#### 11. Generación y transformación de imágenes
Crear o modificar imágenes en lugar de analizarlas.
- **Tecnología:** autoencoders y VAE, GAN, y sobre todo **modelos de difusión** (Stable Diffusion). También super-resolución, *inpainting* (rellenar zonas) y transferencia de estilo.
- **Aplicaciones:** generar imágenes a partir de texto, restaurar fotos antiguas, crear datos sintéticos para entrenar otros modelos, efectos de cámara en móviles.

#### 12. Visión 3D
Recuperar la geometría de la escena a partir de imágenes.
- **Tecnología:** estimación de profundidad con una o dos cámaras (Depth Anything), redes para nubes de puntos (PointNet) y reconstrucción de escenas con NeRF y Gaussian Splatting.
- **Aplicaciones:** conducción autónoma (LiDAR más cámaras), realidad aumentada y virtual, robótica, gemelos digitales.

#### 13. Visión y lenguaje (multimodal)
Unir imagen y texto: describir, preguntar o buscar con lenguaje natural.
- **Tecnología:** CLIP (clasificación *zero-shot*), descripción automática de imágenes (*captioning*), respuesta a preguntas sobre imágenes (VQA), detección guiada por texto (Grounding DINO, OWL-ViT) y modelos de lenguaje con visión (VLM).
- **Aplicaciones:** asistentes que entienden imágenes, buscar fotos escribiendo lo que quieres, accesibilidad (describir imágenes a personas ciegas), detectar objetos nunca vistos en el entrenamiento.

## Guía

Un capítulo por aplicación, en el mismo orden. Cada uno tiene la teoría, el código en PyTorch y un
dashboard con los resultados del modelo entrenado.

| # | Capítulo | Estado |
| --- | --- | --- |
| 1 | [Clasificación de imágenes](docs/guide/01_clasificacion/index.md) | teoría y ejemplo |
| 2 | [Clasificación multietiqueta y de grano fino](docs/guide/02_multietiqueta.md) | pendiente |
| 3 | [Localización de un objeto](docs/guide/03_localizacion.md) | pendiente |
| 4 | [Detección de objetos](docs/guide/04_deteccion.md) | pendiente |
| 5 | [Segmentación semántica](docs/guide/05_segmentacion_semantica.md) | pendiente |
| 6 | [Segmentación de instancias y panóptica](docs/guide/06_segmentacion_instancias.md) | pendiente |
| 7 | [Estimación de pose y puntos clave](docs/guide/07_pose.md) | pendiente |
| 8 | [Reconocimiento de texto (OCR)](docs/guide/08_ocr.md) | pendiente |
| 9 | [Reconocimiento facial y búsqueda por similitud](docs/guide/09_similitud.md) | pendiente |
| 10 | [Vídeo: seguimiento y reconocimiento de acciones](docs/guide/10_video.md) | pendiente |
| 11 | [Generación y transformación de imágenes](docs/guide/11_generacion.md) | pendiente |
| 12 | [Visión 3D](docs/guide/12_vision_3d.md) | pendiente |
| 13 | [Visión y lenguaje (multimodal)](docs/guide/13_multimodal.md) | pendiente |

## Documentación

Cuatro piezas separadas:

| Carpeta | Contenido | Cómo se genera |
| --- | --- | --- |
| `docs/guide/` | La guía: teoría y explicación de cada caso, en Markdown. Los fragmentos de código se incluyen desde `src/` | se escribe a mano |
| `notebooks/` | Un notebook ejecutado por caso, con la ejecución paso a paso | se ejecuta y se guarda con sus salidas |
| `dashboards/` | Un HTML por caso con los resultados del modelo (métricas, curvas, ejemplos) | desde el código |
| `docs/api/` | Referencia del código a partir de los docstrings | `invoke docs.api` (pdoc) |

`invoke docs.build` genera la web de la guía con MkDocs Material en `docs/site/` e incluye los
notebooks y los dashboards, de modo que cada capítulo enlaza a su ejecución y a sus resultados.
`docs/site/` y `docs/api/` no se versionan.

## Instalación

Python `~3.11` y Poetry 1.8 (entorno virtual en `.venv`):

```bash
poetry install
source .venv/bin/activate
computer-vision init        # crea las carpetas de datos
```

PyTorch está fijado en la 2.2.2, la última versión publicada para Mac con procesador Intel. Esa
versión necesita NumPy 1.x, lo que a su vez limita pyarrow a versiones anteriores a la 22.

## Estructura

```
├── dashboards/        # dashboards HTML de resultados, uno por caso
├── data/              # no se versiona
│   ├── raw/           # datos originales, nunca se modifican (p. ej. oxford_pets/)
│   ├── interim/       # transformaciones intermedias
│   ├── processed/     # datasets finales para entrenar
│   ├── models/        # modelos entrenados
│   └── results/       # métricas, curvas y predicciones de cada capítulo
├── docs/
│   ├── guide/         # la guía en Markdown (fuente de la web), una carpeta o archivo por capítulo
│   ├── api/           # referencia del código (generada, no se versiona)
│   └── site/          # web de la guía (generada, no se versiona)
├── notebooks/         # un notebook ejecutado por capítulo
├── src/computer_vision/
│   ├── config/        # rutas y configuración estática
│   ├── data/          # carga de datos y construcción de datasets
│   ├── models/        # modelos y bucles de entrenamiento
│   ├── experiments/   # experimentos de cada capítulo y sus resultados
│   ├── evaluation/    # métricas y validación
│   ├── visualization/ # gráficos y dashboards
│   ├── scripts.py     # línea de comandos (`computer-vision`)
│   └── settings.py    # valores del .env
├── tasks/             # tareas de invoke
├── tests/             # pytest
├── TODO.md            # capítulos pendientes
└── mkdocs.yml         # configuración de la web de la guía
```

## Herramientas MLOps

| Herramienta | Uso |
| --- | --- |
| Poetry | dependencias y empaquetado |
| invoke | tareas (`invoke --list`) |
| ruff | lint y formato |
| mypy | comprobación de tipos (modo estricto) |
| pytest | tests |
| pdoc | referencia del código (docstrings estilo Google) |
| MkDocs Material + mkdocs-jupyter | web de la guía, con los notebooks |
| commitizen | Conventional Commits y versionado |
| interrogate | cobertura de docstrings |

```bash
invoke classification.run   # capítulo 1: entrena y evalúa, guarda resultados y genera el dashboard
invoke dashboards.build     # regenera los dashboards desde los resultados guardados
invoke dashboards.open      # abre los dashboards en el navegador
invoke dev.all              # formato, lint, mypy, pytest, API y web de la guía: antes de cada commit
invoke dev.test             # tests rápidos, sin red
invoke dev.test --slow      # además, las pruebas con datos reales y pesos preentrenados
invoke docs.serve           # web de la guía en local, se recarga al editar
invoke docs.build           # genera la web en docs/site/
invoke docs.api             # referencia del código en docs/api/ (--serve para verla en vivo)
```

## Versiones

| Versión | Cambios |
| --- | --- |
| 0.1.0 | Esqueleto del proyecto |
| 0.2.0 | Introducción teórica, estructura de la guía (MkDocs) y documentación en español |
| 0.3.0 | Capítulo 1: teoría (con fine-tuning) y ejemplo ResNet-18 frente a ViT-B/16 con transfer learning, notebook y dashboard |
