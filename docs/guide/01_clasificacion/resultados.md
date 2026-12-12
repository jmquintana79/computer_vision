# Resultados

Experimento con la configuración por defecto (`invoke classification.run`): 200 imágenes de
entrenamiento y 100 de validación de Oxford-IIIT Pet (mitad gatos, mitad perros), semilla 42,
15 épocas de cabeza y 3 de fine-tuning. Tiempos medidos en la CPU de un portátil (Intel Core
i7-7700HQ, 4 núcleos).

## Resumen

| Modelo | Estrategia | Precisión | Pérdida | Entrenables | Entrenamiento | Inferencia / imagen |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | Extracción de características | 99 % | 0,048 | 1.026 | 15 s | ~40 ms |
| ResNet-18 | Fine-tuning | **100 %** | 0,024 | 8.394.754 | 66 s | ~35 ms |
| ViT-B/16 | Extracción de características | 99 % | 0,036 | 1.538 | 63 s | ~175 ms |
| ViT-B/16 | Fine-tuning | **100 %** | 0,020 | 7.090.946 | 268 s | ~180 ms |

El tiempo de fine-tuning incluye la fase previa de extracción de características, de la que parte.

## Dashboard

El dashboard tiene además las curvas de aprendizaje, las matrices de confusión y las imágenes que
algún modelo falla. Si no se ve aquí, ábrelo
[en una pestaña aparte](../dashboards/01_clasificacion.html) o con
`invoke dashboards.open --name 01_clasificacion`.

<iframe src="../../dashboards/01_clasificacion.html" title="Dashboard del capítulo 1"
        style="width: 100%; height: 900px; border: 1px solid #d0d7de; border-radius: 6px;"></iframe>

## Conclusiones

**1. Las características preentrenadas ya resuelven el problema.** Con el backbone congelado y una
simple capa lineal, los dos modelos aciertan 99 de 100 imágenes de validación, entrenando solo
1.026 parámetros (ResNet) o 1.538 (ViT). Es lo que anticipaba la teoría: ImageNet contiene unas
120 razas de perro y varios tipos de gato, y las características que aprendió ya separan las dos
clases casi en línea recta (el notebook lo muestra proyectándolas a 2 dimensiones).

**2. El fine-tuning corrige los últimos errores y da más seguridad.** Los dos modelos pasan al
100 % y su pérdida se reduce casi a la mitad (de 0,048 a 0,024 en la ResNet y de 0,036 a 0,020 en
el ViT). Una pérdida menor con la misma precisión significa que aciertan con más confianza.

**3. Con esta muestra no se puede decir qué modelo es mejor.** Con 100 imágenes de validación, un
punto de precisión es una sola imagen: 99 % frente a 100 % no es una diferencia fiable. Algunas
señales a favor del ViT: su cabeza llega al 99 % en la época 3, mientras que la de la ResNet oscila
entre el 97 % y el 98 % y no llega al 99 % hasta la última época, la 15. Y su pérdida es siempre algo
menor. Sus características
separan mejor las clases desde el principio.

**4. El coste sí es muy distinto.** El ViT-B/16 tiene casi 8 veces más parámetros (85,8 M frente a
11,2 M), tarda unas 4 veces más en entrenarse y unas 5 veces más en predecir cada imagen en CPU.

**5. Los dos errores son casos ambiguos, y con poca confianza.**

- Un **ragdoll** (gato blanco de pelo largo) que la ResNet con extracción de características toma
  por perro, con un 61 % de confianza.
- Un **japanese chin** (perro pequeño, de cara chata y pelo largo) que el ViT con extracción de
  características toma por gato, con un 64 %.

Ninguno de los dos falla la imagen del otro, y el fine-tuning corrige ambas.

**En resumen:** para un problema tan cercano a ImageNet, la opción más rentable es la más sencilla,
**ResNet-18 con extracción de características**: 99 % en 15 segundos de entrenamiento en CPU. Para
ver diferencias reales entre arquitecturas y estrategias hace falta un problema más difícil, como
distinguir las 37 razas del mismo dataset: es el tema del capítulo 2, clasificación de grano fino.

## Para experimentar

```bash
invoke classification.run --train-per-class 10 --val-per-class 50   # ¿cuántas imágenes hacen falta?
invoke classification.run --fine-tune-epochs 6                      # ¿mejora con más épocas?
invoke classification.run --models resnet18                         # solo la ResNet, en pocos segundos
```
