# Proyecto 2. Caras y desastres naturales en tiempo real

Dos programas que analizan un video (o la cámara) cuadro a cuadro, cada uno con su propia **red neuronal convolucional (CNN)**:

- **Caras:** encuentra cada rostro y dice de quién es (Alberto, Asiatica, El Guero, Morena o Viejito), o "desconocido".
- **Desastres:** mira la escena completa y dice qué desastre ocurre: deslave, incendio, terremoto, tornado o tsunami.

Cada red parte de un notebook del profesor: `CNN_Sportimages` (caras) y `CNNriesgo` (desastres).

```powershell
# Desde la raíz del repositorio (ESC para salir). El video o la cámara se elige en la variable `fuente`
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\4_tiempo_real\tiempo_real_mejorado.py    # caras
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\4_tiempo_real\desastres_tiempo_real.py   # desastres
```

---

## 1. Qué pasa cuando se ejecuta el programa de caras

```
cámara → cuadro → Haar Cascade detecta la cara → recorte 64×64 → CNN (capas) → softmax → nombre o "desconocido"
```

1. **Entra la imagen.** La cámara entrega un cuadro: una tabla de alto × ancho × 3 números (rojo, verde y azul) de 0 a 255. Se reduce a 720 px para que todo sea más rápido.
2. **Haar Cascade detecta las caras.** Es un detector clásico de OpenCV (no es una red neuronal) que busca, en la imagen en grises, patrones de luz y sombra típicos de una cara de frente. Devuelve un recuadro por cada cara. No hace tracking: vuelve a buscar en cada cuadro. La versión mejorada, si no la encuentra, la busca también inclinada o de perfil, y además la sigue unos cuadros si se pierde (seguimiento).
3. **Se prepara la cara.** Se toma el **recorte del 60 % central** del recuadro, para que la red vea la cara y no el fondo; se reduce a 64×64 y se aplica la **normalización**: se divide entre 255 para que los valores queden entre 0 y 1.
4. **La CNN lee la cara**, que pasa por sus capas en orden:
   - **Conv2D**, 3 bloques: cada uno pasa filtros pequeños de 3×3 (**kernel / filtro**) por toda la imagen. Cada filtro detecta un patrón y el resultado son los **mapas de características**: el primer bloque encuentra bordes y colores, el segundo texturas (ojos, cejas) y el tercero formas de la cara. El **padding** rellena los bordes para no perder tamaño y el **stride** (1) es cuántos píxeles avanza el filtro.
   - **LeakyReLU**, después de cada convolución: la función de activación. Deja pasar los valores positivos y reduce los negativos, lo que permite aprender relaciones no lineales.
   - **Max pooling**: reduce la imagen a la mitad quedándose con el valor más alto de cada cuadro de 2×2 (64 → 32 → 16 → 8).
   - **Dropout**: solo actúa al entrenar (apaga neuronas al azar); al predecir no hace nada.
   - **Flatten**: convierte el resultado (8×8×128) en un vector.
   - **Dense**: 128 **neuronas** totalmente conectadas que combinan todo lo detectado. Cada neurona multiplica sus entradas por pesos, las suma y aplica la activación.
   - **Softmax**: la última capa. Da una probabilidad por clase (las 5 personas y "desconocido"), que suman 100 %.
5. **Sale la predicción.** Se elige la clase con mayor probabilidad (**argmax**). Si su probabilidad es menor al **umbral** de 70 %, o si la clase es "desconocido", se dibuja un recuadro rojo con "desconocido"; si no, uno verde con el nombre. La versión mejorada usa el **promedio en el tiempo** de las últimas 5 predicciones de cada cara para que el nombre no parpadee.
6. Se dibuja el resultado y se repite con el siguiente cuadro.

## 2. Qué pasa cuando se ejecuta el programa de desastres

```
video → cuadro → escena completa 96×96 → CNN (capas) → softmax → promedio → "Desastre: X" o "No seguro"
```

1. **Entra la imagen.** Se lee un cuadro del video. Si la red se atrasa, el programa salta cuadros para que el video vaya a su velocidad normal.
2. **Se prepara la escena completa.** Aquí no hay Haar ni tracking: se clasifica **toda la escena**. Cada 3 cuadros, la imagen se reduce a 96×96 y se aplica la **normalización** (dividir entre 255).
3. **La CNN lee la escena.** Tiene las mismas capas que la de caras: 3 bloques Conv2D + LeakyReLU + Max pooling, luego Flatten, Dense y **softmax** con una probabilidad por desastre.
4. **Sale la predicción.** Se hace el **promedio en el tiempo** de las últimas 3 predicciones y se elige la mayor (**argmax**). Si es menor al **umbral** de 50 %, se muestra "No seguro"; si no, "Desastre: incendio", por ejemplo.

## 3. Qué pasa cuando se ejecuta el notebook (entrenamiento)

Los dos notebooks (`2_cnn_caras/CNN_caras.ipynb` y `3_cnn_desastres/CNNriesgo.ipynb`) siguen el mismo flujo del notebook del profesor:

1. **Leer las imágenes.** Cada carpeta de `dataset/` es una clase y su nombre es la etiqueta. Las caras vienen de recortes de Haar (`1_captura_caras/`); los desastres, de cuadros de videos (`3_cnn_desastres/extraer_dataset.py`).
2. **Separar en entrenamiento, validación y prueba.** Con **separación por bloques**: como dos cuadros seguidos de un video son casi iguales, se separan por bloques de cuadros y no al azar. Así la prueba no tiene copias de lo que la red ya vio.
3. **Normalización** (dividir entre 255) y **one-hot**: la respuesta correcta se escribe como un vector; por ejemplo, la clase 2 de 5 es `[0, 0, 1, 0, 0]`.
4. **Definir la CNN**, con las capas del punto 1. Al inicio lleva capas de **aumento de datos (data augmentation)**: al entrenar, cada imagen se voltea, gira, acerca o cambia de brillo al azar, para que la red vea más variedad.
5. **Compilar.** Se elige la **pérdida** (*categorical crossentropy*, entropía cruzada), que mide qué tan lejos está la predicción de la respuesta correcta, y el optimizador **SGD con momentum**, con su **tasa de aprendizaje** (qué tan grande es cada paso al ajustar los pesos).
6. **Entrenar** (`fit`). Se recorren las imágenes en grupos (**mini-batch**) y, con cada grupo, se repiten **las 4 fases del entrenamiento**:
   1. **Forward:** las imágenes pasan por la red y salen predicciones.
   2. **Loss:** se calcula el error con la pérdida.
   3. **Backward (backpropagation):** se calcula cuánto contribuyó cada peso al error (el gradiente).
   4. **Update:** cada peso se mueve un poco en la dirección que reduce el error. Esto es el **descenso de gradiente**; el **momentum** conserva parte del paso anterior.

   Una **época** es una pasada completa por todas las imágenes (se hacen 20). Con **peso por clase**, las clases con menos imágenes pesan más en el error.
7. **Evaluar** con las imágenes de prueba: **accuracy** (porcentaje de aciertos), **matriz de confusión** (qué clase se confunde con cuál) y **precision, recall y F1** por clase. Las curvas de entrenamiento y validación muestran si hay **sobreajuste**: la red memoriza las imágenes de entrenamiento y falla con imágenes nuevas.
8. **Guardar el modelo** (`modelos/*.keras`) y los nombres de las clases (`.json`), que son los que cargan los programas de tiempo real.

---

## 4. Qué se agregó respecto a los notebooks del profesor

**En los dos notebooks:**
- Rutas del proyecto, y las imágenes se redimensionan al leerlas (el original suponía imágenes de 21×28 ya preparadas).
- **Etiqueta según la carpeta:** el conteo original con `dircount` le ponía la clase equivocada a la primera imagen de cada carpeta.
- **Separación por bloques** en lugar de `train_test_split` al azar.
- **3 bloques convolucionales** (el original tenía 1) y Dense de 128 neuronas (antes 32). Con 1 bloque, la red memorizaba las imágenes.
- **Aumento de datos**, **SGD con momentum** con tasa de aprendizaje de 0.01 (antes 0.001 sin momentum) y **peso por clase**.
- Ajustes para Keras 3 (`SGD` sin `decay`, `LeakyReLU(negative_slope=...)`, modelo en `.keras`).

**Solo en caras** (respecto a `CNN_Sportimages`):
- **Recorte del 60 % central:** cada persona se grabó con un fondo distinto y, con más fondo, la red aprendía el fondo en lugar de la cara.
- **Sesiones nuevas:** fotos de Alberto con otra luz y la cabeza girada, y de El Guero, Morena y Asiatica vistos en un celular frente a la cámara.
- **Copias oscurecidas** de las fotos de todas las personas, para que la red no aprenda "oscuro = Alberto".
- **Clase desconocido:** caras de otras personas (dataset público LFW), para que la red no le ponga nombre a cualquiera.

**Solo en desastres** (respecto a `CNNriesgo`):
- Dataset sacado de videos, quitando logos, subtítulos y barras negras.
- Imágenes de 96×96 (antes 21×28).
- **Label smoothing:** se le pide a la red 92 % en la clase correcta en lugar de 100 %, para que no dé casi 100 % cuando duda.
- **Recorte de gradiente:** evita que un paso de entrenamiento demasiado grande desestabilice la red.

**Nuevo, no estaba en los notebooks:** los programas de tiempo real (`4_tiempo_real/`), con el umbral, el promedio en el tiempo y, en caras, la detección extra y el seguimiento de la versión mejorada.

---

## Para profundizar

Apuntes del curso: [Redes Neuronales y Backpropagation](https://ealcaraz85.github.io/IA.io/#org148604f) · [Descenso por Gradiente](https://ealcaraz85.github.io/IA.io/#org2da32fa) · [Redes Neuronales Convolucionales (CNN)](https://ealcaraz85.github.io/IA.io/#org84f0ba4) · [Métricas de Evaluación](https://ealcaraz85.github.io/IA.io/#org2921936) · [Haarcascades](https://ealcaraz85.github.io/IA.io/#org271514d)
