# 1. Clasificación de imágenes

> **Estado:** teoría y ejemplo listos

## Qué es

Asignar una etiqueta a toda la imagen: "perro" o "gato", el dígito 0–9, "coche" o "camión".

- **Tecnología:** redes convolucionales (CNN) con capas de convolución y pooling. Las arquitecturas clásicas son LeNet, VGG y ResNet. El punto de partida típico es el *transfer learning*: ajustar a tu problema (*fine-tuning*) un modelo ya entrenado con ImageNet. Más adelante llegan los Vision Transformers (ViT).
- **Aplicaciones:** reconocer dígitos escritos a mano (MNIST), control de calidad (pieza correcta o defectuosa), clasificar especies, diagnóstico básico con imágenes médicas.

## El ejemplo: ResNet-18 frente a ViT-B/16

Clasificamos fotos de **gatos y perros** del dataset Oxford-IIIT Pet con dos modelos preentrenados
en ImageNet, una CNN y un transformer, y cada uno con las dos estrategias de transfer learning:

| | ResNet-18 (CNN) | ViT-B/16 (transformer) |
| --- | --- | --- |
| **Extracción de características** | backbone congelado, solo se entrena la cabeza | ídem |
| **Fine-tuning** | además, el último bloque (`layer4`) | además, el último bloque del encoder |

Con una muestra pequeña (200 imágenes de entrenamiento y 100 de validación) todo cabe en una CPU
de portátil, y se puede comparar precisión, tamaño, velocidad y en qué imágenes falla cada uno.

## Páginas del capítulo

1. **[Teoría](teoria.md):** redes convolucionales, arquitecturas clásicas, ImageNet, transfer
   learning, fine-tuning en detalle y Vision Transformers.
2. **[Implementación](implementacion.md):** el código del ejemplo, pieza a pieza, con la
   explicación de cada decisión.
3. **[Notebook](notebook.ipynb):** la ejecución paso a paso, con sus salidas, imágenes y
   gráficos.
4. **[Resultados](resultados.md):** el dashboard con la comparación de los cuatro modelos y las
   conclusiones.

## Cómo ejecutarlo

```bash
invoke classification.run        # descarga los datos, entrena los 4 modelos y genera el dashboard
invoke dashboards.open --name 01_clasificacion
```

La primera vez descarga el dataset (unos 800 MB) y los pesos preentrenados (unos 45 MB la
ResNet-18 y 330 MB el ViT-B/16).
