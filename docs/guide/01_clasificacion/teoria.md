# Teoría

Los conceptos que hay detrás del ejemplo del capítulo: cómo funciona una red convolucional, las
arquitecturas clásicas, qué es ImageNet, cómo se reutiliza un modelo preentrenado (transfer
learning y fine-tuning) y en qué se diferencian los Vision Transformers.

## 1. Por qué redes convolucionales y no una red "normal"

Una red densa (MLP) conecta cada píxel con cada neurona. Con una imagen de 224×224×3, que son
150.528 valores, una primera capa de solo 1.000 neuronas ya necesita **150 millones de pesos**.
Además, la red no sabe que dos píxeles vecinos están relacionados: si aplanas la imagen, pierdes su
estructura espacial.

Las CNN aprovechan dos propiedades de las imágenes:

- **Localidad:** lo importante para reconocer un borde o una textura está en una zona pequeña. Cada
  neurona mira solo una ventana de la imagen, por ejemplo de 3×3.
- **Pesos compartidos:** un detector de bordes verticales sirve igual arriba a la izquierda que
  abajo a la derecha. El mismo filtro se desliza por toda la imagen. Por eso un objeto desplazado
  produce la misma respuesta, solo que desplazada (*equivarianza a la traslación*).

Resultado: una capa convolucional con 64 filtros de 3×3 sobre una imagen RGB tiene solo
3·3·3·64 + 64 = **1.792 parámetros**, frente a los millones de la MLP.

## 2. Las piezas de una CNN

### Convolución

- Un **filtro** o *kernel* (p. ej. 3×3×canales) se desliza sobre la imagen. En cada posición se
  multiplica elemento a elemento y se suma. El resultado es un **mapa de características**
  (*feature map*) que indica dónde aparece el patrón que detecta ese filtro.
- Cada capa tiene muchos filtros (32, 64, 128...), así que la salida tiene tantos canales como
  filtros.
- Hiperparámetros:
    - **stride:** cuántos píxeles salta el filtro en cada paso.
    - **padding:** relleno con ceros en los bordes para no perder tamaño.
- Los filtros **no se diseñan a mano**: se aprenden con *backpropagation*.

Tamaño de salida, con entrada $W$, kernel $K$, padding $P$ y stride $S$:

$$
W_{out} = \frac{W - K + 2P}{S} + 1
$$

### Activación (ReLU)

Tras cada convolución se aplica $\max(0, x)$. Sin una no linealidad, apilar capas equivaldría a
una sola capa lineal.

### Pooling

Reduce el tamaño del mapa resumiendo zonas. Lo más habitual es **max pooling 2×2**: de cada bloque
de 4 valores se queda el mayor, y el ancho y el alto se reducen a la mitad. Para qué sirve:

- Menos cálculo.
- Algo de tolerancia a pequeños desplazamientos.
- Cada capa siguiente "ve" una zona mayor de la imagen original (**campo receptivo**).

Las redes modernas suelen terminar con **global average pooling**: la media de cada canal, lo que
deja un vector por imagen.

### Cabeza de clasificación

Una o varias capas densas convierten ese vector en una puntuación por clase (*logits*). **Softmax**
las convierte en probabilidades. Se entrena con la pérdida de **entropía cruzada**
(*cross-entropy*).

### La jerarquía de características

Las primeras capas aprenden bordes y colores, las intermedias texturas y formas, y las últimas
partes de objetos: ojos, ruedas, orejas. Esta jerarquía es la que hace posible el *transfer
learning*.

## 3. Arquitecturas clásicas

| Arquitectura | Año | Idea clave | Parámetros |
| --- | --- | --- | --- |
| **LeNet-5** | 1998 | La primera CNN práctica: conv → pool → conv → pool → densas. Leía dígitos de cheques | ~60 mil |
| **AlexNet** | 2012 | La misma idea, mucho más grande, con ReLU, *dropout* y GPU. Ganó ImageNet por goleada y desató el boom del deep learning | ~60 millones |
| **VGG** | 2014 | Solo filtros 3×3 apilados: dos 3×3 ven lo mismo que un 5×5 con menos parámetros. Muy regular y fácil de entender, pero pesada | ~138 millones |
| **ResNet** | 2015 | **Conexiones residuales**: permiten entrenar redes de 50, 101 o 152 capas | 11 M (ResNet-18), 25 M (ResNet-50) |

**Por qué ResNet es tan importante.** Antes de ResNet, añadir capas a partir de cierto punto
empeoraba el resultado, incluso en entrenamiento. Era el problema de la degradación: el gradiente
se desvanece al atravesar tantas capas. ResNet hace que cada bloque aprenda solo la *diferencia*
respecto a su entrada:

$$
y = F(x) + x
$$

Si un bloque no aporta nada, le basta con aprender $F(x) = 0$ y deja pasar la entrada tal cual. El
atajo $+x$ además da al gradiente un camino directo hacia atrás. Junto con *Batch Normalization*,
esto convirtió a ResNet en el backbone por defecto durante años. Sigue siendo el mejor punto de
partida para aprender.

Después llegaron familias más eficientes, como MobileNet (móviles), EfficientNet y ConvNeXt (una
CNN modernizada con ideas de los transformers), pero los conceptos son los mismos.

## 4. ImageNet

**ImageNet** es una gran base de datos pública de imágenes etiquetadas, creada para investigar en
reconocimiento visual. Es el dataset más influyente de la historia de computer vision.

### Qué contiene

- **Origen:** la creó el equipo de Fei-Fei Li (Princeton y Stanford) y se presentó en 2009.
- **Tamaño completo:** unos **14 millones de imágenes** repartidas en unas **21.000 categorías**. A
  esta versión se la llama ImageNet-21k.
- **Organización:** las categorías siguen la jerarquía de **WordNet**, un diccionario que agrupa
  conceptos de lo general a lo concreto. Por ejemplo: animal → mamífero → perro → golden retriever.
- **Cómo se etiquetó:** las imágenes se descargaron de internet y miles de personas las revisaron a
  mano a través de Amazon Mechanical Turk, una plataforma de microtareas pagadas.

### ImageNet-1k: la versión que se usa casi siempre

Cuando se habla de "un modelo entrenado con ImageNet", casi siempre se refiere a un subconjunto
más pequeño, **ImageNet-1k**:

- **1.000 clases**, muy variadas: animales, objetos, vehículos, comida... Curiosamente, unas 120
  son razas de perro, así que los modelos se vuelven muy buenos distinguiendo detalles finos.
- **Unos 1,28 millones de imágenes** de entrenamiento y 50.000 de validación.

Es el subconjunto de la competición **ILSVRC** (ImageNet Large Scale Visual Recognition Challenge),
que se celebró cada año entre 2010 y 2017. Los equipos competían por el menor error **top-5**: el
porcentaje de imágenes en las que la clase correcta no estaba entre las 5 más probables del
modelo.

### Por qué es tan importante

En la competición se vio el salto del deep learning:

| Año | Modelo | Error top-5 |
| --- | --- | --- |
| 2011 | Métodos clásicos (características hechas a mano) | ~26 % |
| 2012 | **AlexNet** (CNN) | ~15 % |
| 2014 | VGG / GoogLeNet | ~7 % |
| 2015 | **ResNet** | ~3,6 % |

- **2012:** AlexNet redujo el error casi a la mitad de golpe. Ese momento se considera el inicio
  del boom del deep learning.
- **2015:** ResNet bajó del ~5 % que se estimó para una persona etiquetando esas mismas imágenes.

Hoy la competición ya no existe, pero ImageNet sigue siendo:

1. **La vara de medir:** cada arquitectura nueva publica su precisión en ImageNet para compararse
   con las demás.
2. **La base del transfer learning:** al aprender a distinguir 1.000 clases tan variadas, un
   modelo desarrolla características visuales genéricas (bordes, texturas, formas, partes de
   objetos) que sirven para casi cualquier otro problema. Por eso "un modelo preentrenado" casi
   siempre significa "preentrenado con ImageNet".

### Cómo nos afecta en la práctica

- **No hace falta descargarlo.** Pesa unos 150 GB y requiere registro. Al cargar en PyTorch
  `resnet18(weights=ResNet18_Weights.DEFAULT)` se descargan solo los **pesos** ya entrenados, unos
  45 MB.
- **De ahí sale la normalización "mágica"** que aparece en todos los ejemplos:
  `mean=[0.485, 0.456, 0.406]` y `std=[0.229, 0.224, 0.225]`. Son la media y la desviación de los
  canales rojo, verde y azul calculadas sobre ImageNet. Nuestras imágenes deben normalizarse igual
  para que el modelo preentrenado las "entienda".
- **Hay versiones reducidas para aprender** sin semejante volumen:
    - **Imagenette:** 10 clases fáciles de ImageNet, unas 13.000 imágenes. Ideal para experimentar
      rápido.
    - **Tiny ImageNet:** 200 clases a 64×64 píxeles.

### Limitaciones

- **Etiquetas con errores:** se estima que un pequeño porcentaje de las imágenes está mal
  etiquetado.
- **Sesgos:** son sobre todo fotos de internet tomadas en países occidentales. Un modelo puede
  rendir peor con imágenes de otros contextos, o con imágenes médicas o industriales, muy distintas
  de una foto común.
- **Licencia:** solo para investigación no comercial. Las imágenes siguen perteneciendo a sus
  autores.
- **Problemas éticos:** en 2019 se retiraron muchas imágenes de la categoría "persona" por
  etiquetas ofensivas, y en 2021 se difuminaron las caras que aparecían en el resto de imágenes.

## 5. Transfer learning

**El problema:** entrenar una ResNet desde cero necesita del orden de millones de imágenes
etiquetadas y días de GPU. Normalmente tendremos unos cientos o miles.

**La solución:** usar una red ya entrenada con ImageNet. Sus primeras capas ya saben detectar
bordes, texturas y formas, y eso sirve para casi cualquier problema visual. Solo hay que adaptar el
final.

Hay dos formas, de menos a más agresiva:

1. **Extracción de características:** se **congela** todo el backbone (sus pesos no se actualizan)
   y solo se entrena una cabeza nueva con nuestras clases. Es rápido, necesita pocos datos y
   sobreajusta poco.
2. **Fine-tuning:** además se descongela todo o parte del backbone (normalmente las últimas capas)
   y se entrena con una **tasa de aprendizaje pequeña**, para ajustar las características sin
   destruir lo aprendido. Da mejores resultados si hay datos suficientes.

| | Los datos se parecen a ImageNet | Los datos son muy distintos (rayos X, satélite) |
| --- | --- | --- |
| **Pocos datos** | extracción de características | fine-tuning de las últimas capas, con cuidado |
| **Muchos datos** | fine-tuning completo | fine-tuning completo |

Detalle práctico: las imágenes deben prepararse **igual que en el preentrenamiento**. Tamaño típico
224×224 y normalización con la media y la desviación de ImageNet.

En PyTorch, con `torchvision`, adaptar una ResNet a nuestras clases son pocas líneas:

```python
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)           # backbone pretrained on ImageNet

for param in model.parameters():            # feature extraction: freeze the backbone
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 2)   # new head: e.g. cat vs dog
preprocess = weights.transforms()           # same resize + normalisation as in pretraining
```

La extracción de características es casi automática. El fine-tuning tiene más decisiones y más
trampas, así que se explica en detalle en la sección siguiente.

## 6. Fine-tuning en detalle

### Qué significa entrenar y congelar

En cada lote de imágenes, el entrenamiento hace siempre lo mismo:

1. **Forward:** la red calcula sus predicciones.
2. **Pérdida:** se mide cuánto se equivoca (entropía cruzada).
3. **Backward:** *backpropagation* calcula el gradiente de la pérdida respecto a cada parámetro:
   en qué dirección cambiarlo para equivocarse menos.
4. **Actualización:** el optimizador mueve cada parámetro $\theta$ un paso pequeño en contra de su
   gradiente, con una **tasa de aprendizaje** $\eta$:

$$
\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}
$$

**Congelar** un parámetro (`requires_grad = False` en PyTorch) significa que no se le calcula
gradiente y el optimizador no lo toca: se queda tal como se aprendió en ImageNet. Además ahorra
cálculo y memoria, porque el backward se detiene en la primera capa entrenable.

Vista así, **extracción de características y fine-tuning son el mismo mecanismo**. Solo cambia
dónde está la frontera entre lo congelado y lo que se entrena:

| Estrategia | Qué se entrena | Parámetros entrenables (ResNet-18) | (ViT-B/16) |
| --- | --- | --- | --- |
| Extracción de características | solo la cabeza nueva | 1.026 | 1.538 |
| Fine-tuning del último bloque | la cabeza y el último bloque | 8.394.754 | 7.090.946 |
| Fine-tuning completo | todo | 11.177.538 | 85.800.194 |

Son las cifras reales de nuestro ejemplo con 2 clases. En la ResNet-18, el último bloque
(`layer4`) concentra el 75 % de los parámetros; en el ViT-B/16, el último de sus 12 bloques es
solo el 8 %.

### Por qué en dos fases

Una cabeza recién creada tiene pesos aleatorios: sus predicciones son al azar y la pérdida es
grande. Si el backbone está descongelado desde el principio, esos gradientes grandes y sin sentido
viajan hacia atrás y **estropean las características preentrenadas** en los primeros lotes,
precisamente lo que queríamos aprovechar.

Por eso la receta habitual tiene dos fases:

1. **Primero la cabeza:** backbone congelado, se entrena solo la cabeza hasta que predice
   razonablemente (es la extracción de características).
2. **Después el fine-tuning:** se descongelan las últimas capas y se sigue entrenando, partiendo
   de esa cabeza ya entrenada, con tasas de aprendizaje pequeñas.

Es exactamente lo que hace el ejemplo del capítulo: el fine-tuning de cada modelo parte de la
cabeza que dejó su fase de extracción de características.

### Qué capas descongelar

Recuerda la jerarquía de características: las primeras capas detectan bordes y texturas, útiles
para cualquier imagen; las últimas combinan eso en conceptos ligados a las clases de ImageNet. Por
eso se descongela **de atrás hacia delante**:

- **El último bloque** es la opción por defecto con pocos datos. Es la que usa el ejemplo:
  `layer4` en la ResNet-18 y el último bloque del encoder (más su normalización final) en el ViT.
- **Más bloques** si hay más datos o si las imágenes se parecen poco a las de ImageNet (rayos X,
  satélite, microscopio): las características intermedias también necesitan adaptarse.
- **Descongelado progresivo:** se descongela un bloque más cada pocas épocas, de atrás hacia
  delante, para que los cambios entren poco a poco.

Más parámetros entrenables significa más capacidad de adaptarse, pero también más riesgo de
**sobreajustar** (memorizar las pocas imágenes de entrenamiento) y más coste.

### La tasa de aprendizaje: la decisión más importante

- **Pequeña:** entre 10 y 100 veces menor que si se entrenara desde cero. Los pesos
  preentrenados ya son buenos y solo necesitan correcciones. Con una tasa demasiado grande la red
  sufre **olvido catastrófico** (*catastrophic forgetting*): pierde lo aprendido en ImageNet y lo
  sustituye por lo que pueda sacar de nuestras pocas imágenes.
- **Discriminativa:** cada grupo de parámetros con su propia tasa. La cabeza, que aprende algo
  nuevo, va más rápida que el backbone, que solo se ajusta. En el ejemplo: cabeza $3 \cdot 10^{-4}$;
  último bloque de la ResNet $10^{-4}$ y del ViT $2 \cdot 10^{-5}$ (los ViT son más sensibles).
- **Decaimiento por capas** (*layer-wise learning rate decay*), habitual con ViT al descongelar
  muchas capas: cada capa más cerca de la entrada recibe una tasa menor. Con $L$ capas y un factor
  $\gamma < 1$, la capa $l$ usa:

$$
\eta_l = \eta_{base} \cdot \gamma^{\,L - l}
$$

### Planificador: calentamiento y decaimiento coseno

La tasa de aprendizaje no tiene por qué ser fija. El ejemplo usa la combinación más habitual,
**calentamiento lineal** (*warm-up*) seguido de **decaimiento coseno**. Con $T$ pasos (lotes) de
entrenamiento en total, de los que $T_w$ son de calentamiento:

$$
\eta(t) =
\begin{cases}
\eta_{max} \, \dfrac{t + 1}{T_w} & \text{si } t < T_w \\[6pt]
\eta_{max} \, \dfrac{1}{2}\left(1 + \cos\left(\pi \, \dfrac{t - T_w}{T - T_w}\right)\right) & \text{si } t \ge T_w
\end{cases}
$$

- **Calentamiento:** en los primeros lotes, el optimizador aún no tiene buenas estimaciones de la
  escala de los gradientes. Empezar con una tasa pequeña evita saltos bruscos que estropeen los
  pesos preentrenados.
- **Decaimiento coseno:** la tasa baja suavemente hasta cero, de modo que los últimos pasos son
  pequeños y precisos.

### Optimizador y regularización

- **AdamW:** Adam con *weight decay* desacoplado. Es el estándar para ViT; con CNN también es muy
  habitual SGD con momento. El ejemplo usa AdamW en los dos modelos para compararlos en igualdad
  de condiciones.
- **Weight decay:** penaliza los pesos grandes y frena el sobreajuste.
- **Aumentación de datos:** en cada época, cada imagen de entrenamiento se ve con un recorte, un
  zoom y un volteo horizontal aleatorios. Con pocas imágenes es la regularización más eficaz. Solo
  se aplica al entrenar: la validación usa el preprocesado del preentrenamiento, sin azar.
- **Parada temprana** (*early stopping*): vigilar la pérdida de validación y quedarse con el
  modelo de la mejor época.

### BatchNorm: el detalle que más errores causa

*Batch Normalization* normaliza cada canal con la media y la varianza **del lote** mientras se
entrena, y a la vez va acumulando una media móvil de ambas, que es la que usa al evaluar. El
problema:

- `model.train()` hace que **todas** las capas BatchNorm actualicen esas medias móviles, aunque sus
  pesos estén congelados.
- Con lotes pequeños (16 imágenes en el ejemplo), las estadísticas de cada lote son ruidosas y
  sobrescriben las buenas, calculadas sobre millones de imágenes de ImageNet. El modelo empeora sin
  que haya cambiado ningún peso.

La solución es dejar en **modo evaluación las BatchNorm congeladas** después de cada
`model.train()`, para que sigan usando las estadísticas de ImageNet. Las del bloque descongelado sí
se adaptan. Los ViT no tienen este problema: usan *Layer Normalization*, que normaliza cada imagen
por separado, sin estadísticas de lote.

### Cómo leer las curvas de aprendizaje

| Síntoma | Diagnóstico | Qué probar |
| --- | --- | --- |
| La precisión de entrenamiento sube y la de validación se estanca o baja | sobreajuste | menos capas descongeladas, más aumentación, menos épocas, tasa menor |
| Las dos se quedan bajas | el modelo no se adapta lo suficiente | descongelar más bloques, más épocas, tasa algo mayor |
| La pérdida de validación se dispara en la primera época de fine-tuning | tasa demasiado grande (olvido) | bajar la tasa del backbone, alargar el calentamiento |
| Entrenamiento algo por debajo de validación | normal con aumentación de datos | nada: las imágenes de entrenamiento son más difíciles a propósito |

### El coste

- **Extracción de características:** el backbone recorre cada imagen **una sola vez**, solo hacia
  delante. Las épocas de la cabeza trabajan con vectores ya calculados y apenas cuestan.
- **Fine-tuning:** en **cada época**, cada imagen recorre el modelo entero hacia delante y la parte
  descongelada hacia atrás, y hay que guardar las activaciones intermedias para el backward. Es
  mucho más lento y necesita más memoria.

En CPU la diferencia es enorme, sobre todo con el ViT-B/16: es una de las cosas que muestra el
dashboard de resultados.

### Receta práctica

1. Preprocesar las imágenes **igual que en el preentrenamiento**.
2. **Extracción de características:** congelar el backbone y entrenar la cabeza (tasa del orden
   de $10^{-3}$). Es la referencia que hay que mejorar.
3. Si hace falta más, **fine-tuning del último bloque**: partir de la cabeza entrenada, tasas
   discriminativas (cabeza $\sim 3 \cdot 10^{-4}$, backbone $\sim 10^{-4}$ en CNN y
   $\sim 10^{-5}$ en ViT), AdamW, calentamiento y decaimiento coseno, aumentación de datos y
   BatchNorm congeladas en modo evaluación.
4. Vigilar la validación y descongelar más bloques **solo si mejora**.

## 7. Vision Transformers (ViT)

En 2020 se llevó a las imágenes la arquitectura **transformer**, la de los modelos de lenguaje:

1. La imagen se corta en **parches**, por ejemplo de 16×16 píxeles. Una imagen de 224×224 da 196
   parches.
2. Cada parche se aplana y se proyecta a un vector, y así se convierte en un "token", como una
   palabra en una frase.
3. Se suma un **embedding de posición**, porque el transformer por sí solo no sabe dónde estaba
   cada parche.
4. Se añade un token especial **[CLS]**, y varias capas de **self-attention** dejan que cada parche
   "mire" a todos los demás.
5. La salida del token [CLS] pasa a la cabeza de clasificación.

**Diferencia clave con las CNN:** una CNN *asume* de fábrica localidad y equivarianza a la
traslación; es lo que se llama **sesgo inductivo**. Un ViT no asume nada y relaciona cualquier
parche con cualquier otro desde la primera capa.

- **Ventaja:** captura relaciones globales y escala mejor con muchos datos y modelos grandes.
- **Inconveniente:** con pocos datos rinde peor que una CNN, porque tiene que aprender desde cero
  lo que la CNN ya trae. Por eso casi siempre se usa **preentrenado** (en ImageNet-21k, o con
  métodos autosupervisados como DINO).
- **Variantes:** DeiT (entrena con menos datos), Swin Transformer (atención por ventanas, vuelve a
  introducir la localidad).

## Referencias

- LeCun et al. (1998). *Gradient-Based Learning Applied to Document Recognition* (LeNet-5).
- Deng et al. (2009). *ImageNet: A Large-Scale Hierarchical Image Database*. [image-net.org](https://www.image-net.org/)
- Krizhevsky, Sutskever y Hinton (2012). *ImageNet Classification with Deep Convolutional Neural Networks* (AlexNet).
- Simonyan y Zisserman (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG). [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- Russakovsky et al. (2015). *ImageNet Large Scale Visual Recognition Challenge*. [arXiv:1409.0575](https://arxiv.org/abs/1409.0575)
- He et al. (2015). *Deep Residual Learning for Image Recognition* (ResNet). [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Dosovitskiy et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT). [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Touvron et al. (2020). *Training data-efficient image transformers & distillation through attention* (DeiT). [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)
- Liu et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
- Yosinski et al. (2014). *How transferable are features in deep neural networks?* [arXiv:1411.1792](https://arxiv.org/abs/1411.1792)
- Ioffe y Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
- Loshchilov y Hutter (2016). *SGDR: Stochastic Gradient Descent with Warm Restarts* (decaimiento coseno). [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
- Loshchilov y Hutter (2017). *Decoupled Weight Decay Regularization* (AdamW). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Howard y Ruder (2018). *Universal Language Model Fine-tuning for Text Classification* (tasas discriminativas y descongelado progresivo). [arXiv:1801.06146](https://arxiv.org/abs/1801.06146)
- Kumar et al. (2022). *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution* (por qué entrenar primero la cabeza). [arXiv:2202.10054](https://arxiv.org/abs/2202.10054)
- [Imagenette](https://github.com/fastai/imagenette): subconjunto de 10 clases de ImageNet.
- [Modelos preentrenados de torchvision](https://pytorch.org/vision/stable/models.html)
