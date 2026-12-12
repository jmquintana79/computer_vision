# Computer Vision con PyTorch

Aprendizaje práctico de computer vision con deep learning: un capítulo por aplicación, de menor a
mayor complejidad. Cada capítulo explica la teoría, la implementa en PyTorch y muestra los
resultados del modelo entrenado en un dashboard.

## Hilo común

Casi todo se construye sobre una red troncal (*backbone*) que extrae características de la imagen,
primero CNN (ResNet) y ahora también ViT. Encima de ella se añade una "cabeza" según la tarea:
clasificar, regresar cajas, segmentar píxeles o generar. Por eso, dominar bien la clasificación con
PyTorch (nivel 1) y el *transfer learning* es la base de todo lo demás.

## Capítulos

| # | Capítulo | Estado |
| --- | --- | --- |
| 1 | [Clasificación de imágenes](01_clasificacion/index.md) | teoría y ejemplo |
| 2 | [Clasificación multietiqueta y de grano fino](02_multietiqueta.md) | pendiente |
| 3 | [Localización de un objeto](03_localizacion.md) | pendiente |
| 4 | [Detección de objetos](04_deteccion.md) | pendiente |
| 5 | [Segmentación semántica](05_segmentacion_semantica.md) | pendiente |
| 6 | [Segmentación de instancias y panóptica](06_segmentacion_instancias.md) | pendiente |
| 7 | [Estimación de pose y puntos clave](07_pose.md) | pendiente |
| 8 | [Reconocimiento de texto (OCR)](08_ocr.md) | pendiente |
| 9 | [Reconocimiento facial y búsqueda por similitud](09_similitud.md) | pendiente |
| 10 | [Vídeo: seguimiento y reconocimiento de acciones](10_video.md) | pendiente |
| 11 | [Generación y transformación de imágenes](11_generacion.md) | pendiente |
| 12 | [Visión 3D](12_vision_3d.md) | pendiente |
| 13 | [Visión y lenguaje (multimodal)](13_multimodal.md) | pendiente |

## Estructura de cada capítulo

1. **Qué es:** la tarea, la tecnología involucrada y sus aplicaciones.
2. **Teoría:** los conceptos y las fórmulas necesarias.
3. **Implementación en PyTorch:** el código del proyecto y su notebook.
4. **Resultados:** el dashboard con las métricas y ejemplos del modelo entrenado.
5. **Referencias.**
