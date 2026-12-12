# TODO

Capítulos pendientes de la guía, en orden de complejidad. Cada uno tendrá teoría, código en PyTorch
testado, notebook ejecutado y dashboard de resultados, como el capítulo 1. Los ejemplos propuestos
están pensados para entrenar en CPU; se concretan al empezar cada capítulo. Cada tarea se elimina
de esta lista cuando se termina.

## 2. Clasificación multietiqueta y de grano fino

Distinguir clases muy parecidas y asignar varias etiquetas a la vez. Ejemplo propuesto: las 37
razas de Oxford-IIIT Pet con ResNet-18 y ViT-B/16, donde sí deberían aparecer diferencias entre
arquitecturas y estrategias. Para multietiqueta: salida sigmoide con pérdida BCE.

## 3. Localización de un objeto

Clasificar el objeto principal y dibujar su caja. Ejemplo propuesto: una CNN con dos cabezas
(clase y caja) sobre las cajas de la cabeza del animal que trae Oxford-IIIT Pet. Introduce la
métrica IoU.

## 4. Detección de objetos

Encontrar todos los objetos de una imagen, cada uno con su caja. Ejemplo propuesto: fine-tuning de
un detector preentrenado de torchvision (Faster R-CNN con MobileNetV3) en el dataset de peatones
Penn-Fudan. Conceptos: anchors, NMS y mAP.

## 5. Segmentación semántica

Clasificar cada píxel de la imagen. Ejemplo propuesto: separar animal, fondo y borde con los mapas
de segmentación de Oxford-IIIT Pet, comparando una U-Net propia con DeepLabV3 preentrenado.

## 6. Segmentación de instancias y panóptica

Separar cada objeto individual píxel a píxel. Ejemplo propuesto: Mask R-CNN de torchvision con las
máscaras de Penn-Fudan, más una demostración de segmentación sin entrenamiento con SAM.

## 7. Estimación de pose y puntos clave

Localizar puntos concretos, como las articulaciones del cuerpo. Ejemplo propuesto: Keypoint R-CNN
preentrenado en COCO para detectar el esqueleto de personas en imágenes, y cómo funcionan los mapas
de calor por punto.

## 8. Reconocimiento de texto (OCR)

Detectar y leer texto en imágenes. Ejemplo propuesto: un reconocedor CRNN con pérdida CTC entrenado
con texto sintético, comparado con un modelo preentrenado de transformers (TrOCR).

## 9. Reconocimiento facial y búsqueda por similitud

Aprender vectores (*embeddings*) que acerquen imágenes parecidas, en vez de clases fijas. Ejemplo
propuesto: *metric learning* con triplet loss sobre las razas de Oxford-IIIT Pet y un buscador de
imágenes similares, comparado con los embeddings de CLIP.

## 10. Vídeo: seguimiento y reconocimiento de acciones

Añadir la dimensión temporal. Ejemplo propuesto: seguimiento de objetos en un clip corto (detector
más un algoritmo de asociación tipo SORT) y reconocimiento de acciones con una CNN 3D preentrenada
de torchvision.

## 11. Generación y transformación de imágenes

Crear imágenes en lugar de analizarlas. Ejemplo propuesto: un autoencoder variacional (VAE), una
GAN pequeña y un modelo de difusión mínimo sobre MNIST o Fashion-MNIST, para comparar los tres
enfoques.

## 12. Visión 3D

Recuperar la geometría de la escena. Ejemplo propuesto: estimación de profundidad con un modelo
monocular preentrenado y reconstrucción de una nube de puntos a partir del mapa de profundidad.

## 13. Visión y lenguaje (multimodal)

Unir imagen y texto. Ejemplo propuesto: clasificación *zero-shot* con CLIP sobre Oxford-IIIT Pet,
comparada con los modelos entrenados del capítulo 1, y búsqueda de imágenes escribiendo una
descripción.
