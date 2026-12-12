# Implementación

El código del ejemplo, pieza a pieza. Los fragmentos se incluyen directamente desde los archivos
de `src/`, así que son siempre el código real y testado. En GitHub se ven como una línea
`--8<--`: para leerlos con el código, usa la web de la guía (`invoke docs.serve`) o abre los
archivos enlazados.

## Mapa del código

| Archivo | Qué hace |
| --- | --- |
| [`data/pets.py`](https://github.com/jmquintana79/computer_vision/blob/main/src/computer_vision/data/pets.py) | Descarga Oxford-IIIT Pet, lee sus particiones oficiales y toma una muestra equilibrada |
| [`models/backbones.py`](https://github.com/jmquintana79/computer_vision/blob/main/src/computer_vision/models/backbones.py) | Construye ResNet-18 y ViT-B/16 con una cabeza nueva y decide qué parámetros se entrenan |
| [`models/training.py`](https://github.com/jmquintana79/computer_vision/blob/main/src/computer_vision/models/training.py) | Bucles de entrenamiento y evaluación: extracción de características y fine-tuning |
| [`experiments/classification.py`](https://github.com/jmquintana79/computer_vision/blob/main/src/computer_vision/experiments/classification.py) | Orquesta el experimento (2 modelos × 2 estrategias) y guarda los resultados |
| [`visualization/dashboards.py`](https://github.com/jmquintana79/computer_vision/blob/main/src/computer_vision/visualization/dashboards.py) | Genera el dashboard HTML a partir de los resultados guardados |

El flujo para cada modelo:

1. Construir el modelo preentrenado con una cabeza nueva de 2 clases.
2. **Fase 1, extracción de características:** congelar el backbone, calcular una vez las
   características de todas las imágenes y entrenar la cabeza sobre ellas.
3. **Fase 2, fine-tuning:** descongelar el último bloque y entrenarlo junto con la cabeza sobre
   las imágenes, con aumentación de datos.
4. Evaluar cada fase sobre las imágenes de validación y guardar métricas, curvas y predicciones.

## 1. Los datos

Oxford-IIIT Pet tiene 7.349 fotos de 37 razas: 12 de gatos y 25 de perros. Sus archivos de
anotaciones dicen, para cada imagen, la raza y la especie (1 gato, 2 perro), que es nuestra
etiqueta. Usamos las dos particiones oficiales: `trainval` para entrenar y `test` para validar,
así nunca se valida con imágenes vistas en el entrenamiento.

De cada partición se toma una **muestra equilibrada** (por defecto 100 imágenes por clase para
entrenar y 50 para validar): con las mismas imágenes de cada clase, el 50 % de precisión es el
nivel del azar y los resultados se leen fácilmente.

El `Dataset` de PyTorch solo tiene que saber cuántas imágenes hay y devolver una, transformada,
con su etiqueta:

```python
--8<-- "src/computer_vision/data/pets.py:getitem"
```

- `convert("RGB")`: unas pocas fotos del dataset están en escala de grises o tienen canal alfa, y
  los modelos esperan exactamente 3 canales.
- `self.transform` convierte la imagen PIL en el tensor normalizado que espera el modelo. Se pasa
  desde fuera porque cada fase usa uno distinto (ver la sección 3).

## 2. El modelo preentrenado con una cabeza nueva

```python
--8<-- "src/computer_vision/models/backbones.py:build"
```

- `weights=...` descarga (una sola vez) los pesos entrenados con ImageNet-1k. En los tests se usa
  `pretrained=False`: la misma arquitectura con pesos aleatorios, sin red.
- La cabeza original clasifica en las 1.000 clases de ImageNet. Se sustituye por una capa lineal
  nueva, con pesos aleatorios, que va de las características del backbone a nuestras 2 clases:
  512 características en la ResNet-18 (tras el *global average pooling*) y 768 en el ViT-B/16 (la
  salida del token [CLS]).
- Cada arquitectura llama distinto a su cabeza (`fc` y `heads.head`). Las funciones `get_head` y
  `set_head` del mismo módulo esconden esa diferencia al resto del código.

## 3. El preprocesado

Para evaluar y para extraer características, las imágenes se preparan **exactamente como en el
preentrenamiento**. torchvision guarda esa receta junto a los pesos (`weights.transforms()`):
redimensionar a 256, recortar el centro a 224×224, pasar a tensor y normalizar con la media y la
desviación de ImageNet.

Para el fine-tuning se añade **aumentación de datos**:

```python
--8<-- "src/computer_vision/models/backbones.py:augment"
```

- `RandomResizedCrop`: recorta una zona aleatoria (entre el 60 % y el 100 % de la imagen) y la
  lleva a 224×224. El modelo ve el animal más cerca o más lejos y en distintas posiciones.
- `RandomHorizontalFlip`: voltea la imagen la mitad de las veces. Un gato reflejado sigue siendo
  un gato.
- La normalización es la misma que en el preentrenamiento: la aumentación cambia qué parte de la
  imagen se ve, no la escala de los valores.

## 4. Fase 1: extracción de características

### Congelar

```python
--8<-- "src/computer_vision/models/backbones.py:freeze"
```

`freeze_backbone` congela todo y vuelve a activar solo la cabeza. `unfreeze_last_blocks` se usa en
la fase 2.

### Calcular las características una sola vez

Con el backbone congelado, la salida del backbone para una imagen es siempre la misma, así que se
calcula **una vez** y se guarda:

```python
--8<-- "src/computer_vision/models/training.py:extract"
```

- El truco: sustituir la cabeza por `nn.Identity()`, que devuelve lo que recibe. El modelo
  devuelve entonces las características que habría pasado a la cabeza. El `finally` vuelve a poner
  la cabeza aunque algo falle.
- `@torch.inference_mode()` desactiva el cálculo de gradientes: menos memoria y más velocidad.
- `model.eval()` pone las capas que se comportan distinto al entrenar (BatchNorm, dropout) en modo
  evaluación.

### Entrenar la cabeza

```python
--8<-- "src/computer_vision/models/training.py:train_head"
```

La cabeza es una simple capa lineal que se entrena sobre los vectores guardados (`TensorDataset`),
sin volver a pasar las imágenes por el backbone. Por eso 15 épocas tardan segundos incluso en CPU.

### El bucle de entrenamiento

Es el mismo para la cabeza y para el fine-tuning, y es el núcleo de cualquier entrenamiento en
PyTorch:

```python
--8<-- "src/computer_vision/models/training.py:train_epoch"
```

- `optimizer.zero_grad()`: PyTorch **acumula** los gradientes; si no se borran, se sumarían a los
  del lote anterior.
- `loss.backward()` calcula el gradiente de cada parámetro con `requires_grad=True`; los
  congelados se saltan.
- `optimizer.step()` aplica la actualización $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$
  (en la versión de AdamW).
- `freeze_batchnorm_stats(model)` justo después de `model.train()`: ver la fase 2.

## 5. Fase 2: fine-tuning

### Descongelar el último bloque

`unfreeze_last_blocks` (en el fragmento de "Congelar") activa `layer4` en la ResNet-18 y el último
bloque del encoder, con su normalización final, en el ViT. La cabeza sigue entrenable y **conserva
lo aprendido en la fase 1**, para no mandar gradientes aleatorios al backbone.

### Una tasa de aprendizaje para cada grupo

```python
--8<-- "src/computer_vision/models/backbones.py:groups"
```

Los optimizadores de PyTorch aceptan una lista de grupos de parámetros, cada uno con su propia
tasa. La cabeza usa $3 \cdot 10^{-4}$ y el último bloque $10^{-4}$ (ResNet) o $2 \cdot 10^{-5}$
(ViT).

### Las BatchNorm congeladas, en modo evaluación

```python
--8<-- "src/computer_vision/models/backbones.py:batchnorm"
```

Sin esto, las BatchNorm de los bloques congelados de la ResNet recalcularían sus medias con lotes
de 16 imágenes y perderían las estadísticas de ImageNet. En el ViT no hay BatchNorm y la función no
hace nada.

### Calentamiento y decaimiento coseno

```python
--8<-- "src/computer_vision/models/training.py:schedule"
```

`LambdaLR` multiplica la tasa de cada grupo por `factor(paso)`. El planificador avanza un paso por
lote, no por época: con 200 imágenes y lotes de 16 son 13 pasos por época.

### Todo junto

```python
--8<-- "src/computer_vision/models/training.py:fine_tune"
```

## 6. Ejecutarlo y comprobarlo

```bash
invoke classification.run                          # 2 modelos x 2 estrategias, unos minutos en CPU
invoke classification.run --models resnet18        # solo la ResNet, mucho más rápido
invoke classification.run --train-per-class 50 --fine-tune-epochs 2
invoke dashboards.open --name 01_clasificacion
```

Los resultados se guardan en `data/results/01_clasificacion/` (métricas, curvas y predicciones) y el
dashboard en `dashboards/01_clasificacion.html`.

Los tests (`invoke dev.test`) comprueban cada pieza sin red ni datos reales: modelos sin pesos
preentrenados, imágenes aleatorias y un dataset falso con la misma estructura de carpetas que el
real. Comprueban, entre otras cosas, que congelar deja entrenable solo la cabeza, que descongelar
añade el último bloque, que la cabeza aprende sobre características separables y que el
planificador calienta y luego decae. Hay además una prueba con imágenes reales y pesos
preentrenados, más lenta, que se lanza con `invoke dev.test --slow`.
