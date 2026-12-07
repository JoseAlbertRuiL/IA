# Proyecto 2. Caras y desastres naturales en tiempo real

Dos programas que trabajan sobre video (o la cámara) cuadro a cuadro, cada uno con su propia CNN:

- **Caras:** Haar Cascade encuentra y recorta cada rostro, y una CNN dice cuál de las 5 personas es, o si es un desconocido.
- **Desastres:** otra CNN mira la escena completa y dice qué desastre está ocurriendo: deslave, incendio, terremoto, tornado o tsunami.

Las dos redes parten de los notebooks base de la clase (`CNN_Sportimages` para caras y `CNNriesgo` para desastres), que corresponden a la sección [Redes Neuronales Convolucionales (CNN)](https://ealcaraz85.github.io/IA.io/#org84f0ba4) de los apuntes del curso. Se conservó su flujo y sus secciones, y se cambió lo necesario para que funcionen con nuestros datos y en tiempo real.

---

## Cómo ejecutarlo

Desde la raíz del repositorio, con el entorno `.venv`:

```powershell
.venv\Scripts\python.exe -m pip install -r Proyectos\Proyecto2_Caras_Desastres\requirements.txt

# Caras con la cámara (ESC para salir). Versión mejorada: también reconoce la cara girada
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\4_tiempo_real\tiempo_real_mejorado.py
# Versión simple (solo caras de frente)
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\4_tiempo_real\tiempo_real.py

# Desastres sobre un video (ESC para salir). El video se elige en la variable `fuente`
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\4_tiempo_real\desastres_tiempo_real.py
```

Para reentrenar, se abre el notebook y se ejecutan todas las celdas: `2_cnn_caras/CNN_caras.ipynb` o `3_cnn_desastres/CNNriesgo.ipynb`.

## Estructura

| Carpeta o archivo | Contenido |
|---|---|
| `comun.py` | Valores y preprocesamiento que comparten el entrenamiento y el tiempo real |
| `1_captura_caras/` | Captura de rostros: `haarcascade.py` (dataset original) y `captura_sesiones.py` (sesiones con otra luz y ángulo) |
| `2_cnn_caras/CNN_caras.ipynb` | Entrenamiento de la CNN de caras (base: `Clases/CNN_Sportimages/CNN.ipynb`) |
| `3_cnn_desastres/` | `extraer_dataset.py` (saca imágenes de los videos) y `CNNriesgo.ipynb` (entrenamiento, base: `CNNriesgo` del profe) |
| `4_tiempo_real/` | `tiempo_real.py` y `tiempo_real_mejorado.py` (caras), `desastres_tiempo_real.py` (desastres) |
| `modelos/` | Redes entrenadas (`caras.keras`, `desastres.keras`) y los nombres de sus clases (`.json`) |

Los datasets (`1_captura_caras/dataset/`, `1_captura_caras/nuevas/`, `3_cnn_desastres/dataset/`) no se suben a git.

---

## 1. Conceptos del curso aplicados al proyecto

Cada concepto enlaza a su sección en los [apuntes del curso](https://ealcaraz85.github.io/IA.io/) e indica dónde aparece en nuestro código. "Notebook de caras" es `2_cnn_caras/CNN_caras.ipynb` y "notebook de desastres" es `3_cnn_desastres/CNNriesgo.ipynb`.

### 1.1 La neurona y el entrenamiento
Apuntes: [Redes Neuronales y Backpropagation](https://ealcaraz85.github.io/IA.io/#org148604f).

- **Neurona:** recibe entradas, cada una con un peso, las combina y aplica una activación: `z = w1·x1 + w2·x2 + … + b`. "Aprender" es encontrar los mejores pesos y sesgos ([¿Qué es una neurona artificial?](https://ealcaraz85.github.io/IA.io/#org65469c0)). Las capas `Dense` de nuestras redes son neuronas de este tipo.
- **Las 4 fases del entrenamiento** ([sección](https://ealcaraz85.github.io/IA.io/#orgdf931ed)). En nuestros notebooks las hace `fit()` en cada lote de imágenes:

| Fase (apuntes) | En nuestro proyecto |
|---|---|
| 1. **Forward:** los datos entran y la red produce una predicción | La imagen pasa por las capas y la red da una probabilidad por clase (*softmax*) |
| 2. **Loss:** se compara la predicción con el valor real | *Categorical crossentropy* (entropía cruzada) en lugar de MSE, porque es clasificación |
| 3. **Backward (backpropagation):** cuánta "culpa" tiene cada peso del error | Keras calcula los gradientes de todos los pesos |
| 4. **Update:** `nuevo_peso = viejo_peso − (learning_rate × gradiente)` | Optimizador SGD con *momentum* |

### 1.2 Descenso de gradiente y optimizador
Apuntes: [Descenso por Gradiente](https://ealcaraz85.github.io/IA.io/#org2da32fa), [Batch / Stochastic / Mini-batch](https://ealcaraz85.github.io/IA.io/#org56aba4e) y [Optimizadores](https://ealcaraz85.github.io/IA.io/#orgc1f8e40).

| Concepto | Valor en el proyecto | Dónde |
|---|---|---|
| **Tasa de aprendizaje (α)**: tamaño del paso en cada actualización | 0.01 (el `CNNriesgo` base usa 0.001) | Notebook de caras, *Creamos el modelo de CNN*; notebook de desastres, *10. Hiperparámetros* |
| **SGD con *momentum*** ("inercia al bajar") | `momentum=0.9` | Notebook de caras, *Creamos el modelo de CNN*; notebook de desastres, *12. Compilar* |
| **Época**: una pasada completa por todo el dataset | 20 | Las mismas secciones |
| **Mini-batch**: cuántos ejemplos por actualización | 64 (caras) y 32 (desastres) | Las mismas secciones |

### 1.3 Red neuronal convolucional (CNN)
Apuntes: [Redes Neuronales Convolucionales (CNN)](https://ealcaraz85.github.io/IA.io/#org84f0ba4). Su "Arquitectura mínima" es exactamente la del `CNNriesgo` base:

```
Base (apuntes):  entrada 21×28×3 → Conv2D(32) → LeakyReLU → MaxPooling → Dropout(0.5) → Flatten → Dense(32) → Dense(clases, softmax)
Nuestra versión: entrada 64×64 (caras) o 96×96 (desastres) → [aumento de datos]
                 → 3 × (Conv2D → LeakyReLU → MaxPooling → Dropout(0.25))   con 32, 64 y 128 filtros
                 → Flatten → Dense(128) → LeakyReLU → Dropout(0.5) → Dense(clases, softmax)
```

| Concepto (apuntes) | Qué hace | En el proyecto |
|---|---|---|
| **Normalización** | Dividir los píxeles entre 255 para que queden de 0 a 1 | `comun.py` → `preparar_cara()` (caras); notebook de desastres → `preparar_escena()` |
| **Kernel / filtro** | Matriz pequeña de pesos (3×3) que barre la imagen. Cada salida es un producto punto con la ventana local: `z = a·w11 + b·w12 + … + i·w33 + bias` | `Conv2D(..., kernel_size=(3, 3))`, 32, 64 y 128 filtros por bloque |
| **Mapas de características** | Cada filtro produce uno. El primer bloque detecta bordes y colores, el segundo texturas y el tercero formas | Salida de cada `Conv2D` (ej. 96×96×32 en desastres) |
| **Padding** | `same` rellena los bordes para conservar el tamaño | `padding='same'` en todas las capas |
| **Stride** | Cuántos píxeles avanza el filtro | 1 (el valor por defecto) |
| **LeakyReLU** | Activación que deja pasar un poco los negativos (`α·z` si `z < 0`); evita "neuronas muertas" | `LeakyReLU(negative_slope=0.1)`, el mismo α = 0.1 de la base (Keras 3 cambió el nombre de `alpha`) |
| **Max pooling** | Toma cada bloque de 2×2 y se queda con el máximo: reduce la imagen a la mitad | `MaxPooling2D((2, 2))` después de cada convolución |
| **Dropout** | Durante el entrenamiento apaga neuronas al azar; en la predicción no se apaga nada | 0.25 después de cada convolución y 0.5 en la capa densa |
| **Flatten** | Convierte el volumen (alto, ancho, canales) en un vector | `Flatten()` (ej. 12×12×128 = 18 432 valores en desastres) |
| **Dense** | Capa totalmente conectada que combina las características detectadas | `Dense(128)` |
| **Softmax** | Una neurona por clase; las salidas son probabilidades que suman 1 y la clase predicha es la mayor (*argmax*). Fórmula estándar: `softmax(zᵢ) = e^zᵢ / Σⱼ e^zⱼ` | Última capa de las dos redes. Los programas de tiempo real usan esa probabilidad para el umbral |
| **One-hot** | La clase 2 se escribe `[0, 0, 1, …]`; encaja con *categorical crossentropy* | `to_categorical()` en los dos notebooks |
| **Data augmentation** (en *Para profundizar*) | Crear variaciones de cada imagen: giros, brillo | Capas `Random*` al inicio de las dos redes. Ver sección 2 y 3 |

### 1.4 Sobreajuste y evaluación
Apuntes: [Métricas de Evaluación para Machine Learning](https://ealcaraz85.github.io/IA.io/#org2921936).

- **Sobreajuste** (así lo definen los apuntes): "el modelo memoriza en vez de generalizar; falla con datos nuevos". Nos pasó en las dos redes: con una sola sesión de fotos o un solo video, la red aprendía el fondo o la toma, no la cara o el desastre. Se combatió con más variedad de datos, aumento de datos y dropout.
- **Entrenamiento / validación / prueba:** los apuntes usan `train_test_split` (al azar). Nosotros separamos **por bloques**, porque dos cuadros seguidos de un video son casi iguales: al azar, la prueba tendría cuadros casi idénticos a los de entrenamiento y saldría inflada. Se hace en las secciones *Creamos Sets de Entrenamiento, Validación y Test* (caras) y *5. Train / validación / test* (desastres).
- **Matriz de confusión, *accuracy*, *precision*, *recall* y F1:** se imprimen con `classification_report` y `confusion_matrix` al final de cada notebook (caras: *Aprendamos de los errores*; desastres: *19. Reporte por clase*). La matriz muestra qué clases se confunden; por ejemplo, tsunami con deslave.

### 1.5 Haar Cascade
Apuntes: [Haarcascades](https://ealcaraz85.github.io/IA.io/#org271514d) (Viola-Jones, cascadas y AdaBoost) y [Reconocimiento de rostros con OpenCV](https://ealcaraz85.github.io/IA.io/#orgcf35716).

- Detector clásico de OpenCV, **no es una red neuronal**: busca patrones de luz y sombra típicos de una cara de frente. Lo usamos solo para **encontrar y recortar** el rostro; la CNN dice **de quién** es.
- Usamos el mismo archivo que los apuntes, `haarcascade_frontalface_alt.xml`, y `detectMultiScale(gray, 1.3, 5)`: el mismo factor de escala 1.3, pero 5 vecinos en lugar de 3, para tener menos caras falsas.
- Los apuntes identifican a la persona con Eigenfaces, Fisherfaces o LBPH. Este proyecto pide una **CNN** para ese paso.
- Dónde: `comun.py` → `cargar_haar()`; captura en `1_captura_caras/haarcascade.py`; tiempo real en `4_tiempo_real/tiempo_real.py`.

### 1.6 Conceptos que agregamos y no vienen en los apuntes

| Concepto | Qué es | Dónde |
|---|---|---|
| ***Label smoothing*** | En lugar de pedirle a la red 100 % en la clase correcta, se le pide 92 % (con 0.1 y 5 clases: 0.9 + 0.1/5). Así no da casi 100 % cuando duda, y en escenas nuevas acierta más | Notebook de desastres, *12. Compilar* |
| **Recorte de gradiente** (`clipnorm`) | Limita el tamaño del gradiente. En una prueba sin él, un entrenamiento se desestabilizó y la red solo devolvía `nan` | Notebook de desastres, *12. Compilar* |
| **Peso por clase** (`class_weight`) | Las clases con menos imágenes pesan más en la pérdida | Notebook de caras, *Entrenamos el modelo*; notebook de desastres, *9. Peso por clase* |
| **Clase "desconocido"** | Una clase extra entrenada con caras de otras personas, para que la red no le ponga nombre a cualquiera | `1_captura_caras/dataset/desconocido/` |
| **Umbral de confianza** | Si la probabilidad del *softmax* es baja, no se afirma nada: "desconocido" (caras, < 70 %) o "No seguro" (desastres, < 50 %) | `4_tiempo_real/` (variable `umbral`) |
| **Promedio de predicciones en el tiempo** | Se promedian las últimas predicciones para que el resultado no salte de un cuadro a otro | `desastres_tiempo_real.py` (`suavizado`); `tiempo_real_mejorado.py` (`promedio`) |
| **CLAHE** | Ecualiza la luz por zonas antes de buscar la cara | `tiempo_real_mejorado.py` → `detectar()` |

---

## 2. Reconocimiento de caras

### Flujo
```
cámara → cuadro reducido a 720 px → Haar Cascade encuentra las caras → recorte del 60 % central, 64×64
       → CNN de caras → nombre (Alberto, persona_2…persona_5) o "desconocido" → recuadro verde o rojo
```

### Qué se agregó respecto al código base (`CNN_Sportimages`) y dónde está

| Qué se agregó | Para qué | Dónde está |
|---|---|---|
| Captura de rostros con Haar (escala 1.3, 5 vecinos) sobre cuadros de 720 px, recortes de 200×200 | Crear el dataset de las 5 personas | `1_captura_caras/haarcascade.py` |
| Recorte del **60 % central** de la cara y tamaño 64×64 | Cada persona se grabó con un fondo distinto: con más fondo, la red aprendía el fondo y no la cara | `comun.py` → `preparar_cara()`. Prueba en el notebook, sección *¿Reconoce la cara o el fondo?* |
| Mismo preprocesamiento al entrenar y en tiempo real | Que la red reciba exactamente la misma imagen en los dos casos | `comun.py` (`preparar_cara()`, `reducir()`, `cargar_haar()`), usado por el notebook y por `4_tiempo_real/` |
| Etiqueta según la carpeta de cada imagen | El conteo original con `dircount` le ponía la clase equivocada a la primera imagen de cada carpeta | Notebook, sección *Cargar set de Imágenes* |
| **Sesiones nuevas** de `Alberto`: poca luz, luz de frente, luz de lado y cabeza girada (610 fotos) | Con la cámara no lo reconocía: todas sus fotos eran de una sola sesión con luz fuerte | Captura: `1_captura_caras/captura_sesiones.py`. Lectura: notebook, sección *Cargar set de Imágenes* (carpeta `nuevas/`) |
| **Copias oscurecidas** de las fotos de las 5 personas, solo en entrenamiento | Evitar que la red aprenda "oscuro = Alberto", ya que solo él tenía fotos con poca luz | Notebook, sección *Creamos Sets de Entrenamiento, Validación y Test* |
| Separación por bloques: 70 % / 15 % / 15 % de cada persona y de cada sesión | Medir con fotos que la red no vio (ver 1.4) | Notebook, sección *Creamos Sets de Entrenamiento, Validación y Test* |
| **Clase `desconocido`** con 2000 caras de otras personas (dataset público LFW) | Sin ella, la red siempre elegía una de las 5 personas: a 85 % de los desconocidos les ponía nombre | `1_captura_caras/dataset/desconocido/`. Se lee sola como una carpeta más |
| 3 bloques convolucionales (antes 1) y **aumento de datos**: volteo, rotación, zoom, brillo y contraste | Reconocer la cara con otra posición o luz, no solo la misma foto | Notebook, sección *Creamos el modelo de CNN* |
| SGD con α = 0.01 y *momentum* 0.9, y **peso por clase** | Aprender más rápido y que las clases con más fotos no dominen | Notebook, secciones *Creamos el modelo de CNN* y *Entrenamos el modelo* |
| Keras 3: `SGD` sin `legacy` ni `decay`, `LeakyReLU(negative_slope=...)`, modelo en `.keras` | Que el código corra con la versión instalada | Notebook, varias celdas |
| Tiempo real con umbral de 70 %: debajo de eso, o si la clase es `desconocido`, recuadro rojo | Mostrar "desconocido" en lugar de un nombre dudoso | `4_tiempo_real/tiempo_real.py` |
| **Detección mejorada**: si el Haar normal no encuentra la cara, prueba luz ecualizada (CLAHE) con pasos más finos, gira el cuadro ±15° y ±30°, y usa el Haar de perfil | Seguir encontrando la cara con la cabeza inclinada o girada | `4_tiempo_real/tiempo_real_mejorado.py` → `detectar()` |
| **Seguimiento**: una cara nueva debe aparecer 2 cuadros seguidos, se recuerda 10 cuadros si se pierde y se promedian sus últimas 5 predicciones | Menos caras falsas y que el nombre no parpadee | `4_tiempo_real/tiempo_real_mejorado.py` → clase `Seguimiento` |

### Resultados

| Prueba | Resultado |
|---|---|
| Test del notebook (1057 imágenes que no entrenaron) | 97.9 % de aciertos |
| `Alberto` en fotos de sus sesiones nuevas que la red no vio | 90 % reconocido |
| 500 caras de personas que la red nunca vio | 97 % salen como "desconocido" en pantalla |
| Cara de una persona pegada sobre el fondo de otra | Dice el dueño de la **cara** 80 % y el del fondo 8 % |
| Cámara: `Alberto` con poca luz / frente a otra pared | Lo reconoce (antes de las sesiones nuevas lo confundía con `persona_3`) |
| Cámara: una cara desconocida en un celular | "desconocido" (antes de la clase `desconocido`, `persona_3`) |

---

## 3. Desastres naturales

### Flujo
```
video → cada 3 cuadros, la escena completa reducida a 96×96 → CNN de desastres (softmax: una probabilidad por desastre)
      → promedio de las últimas 3 predicciones → "Desastre: <clase>" o "No seguro" si la probabilidad es menor a 50 %
```
Se clasifica **toda la escena**: no hay tracking ni detección de regiones.

### Qué se agregó respecto al código base (`CNNriesgo`) y dónde está

| Qué se agregó | Para qué | Dónde está |
|---|---|---|
| **Dataset a partir de videos**: tramos sin cortes de cada video, recortando logos, subtítulos, barras negras y controles de grabación | Que la red aprenda el desastre y no los letreros de cada video | `3_cnn_desastres/extraer_dataset.py` → `VIDEOS` y `TOMAS` (la última columna es la zona útil de cada tramo) |
| Máximo 150 imágenes por lugar | Que un video largo no domine su clase | `extraer_dataset.py` → `MAX_POR_LUGAR`, `pasos()` |
| El video de la demostración (`sin nombre.mp4`) también se guarda completo, con sus letreros (lugar `v00`) | Que la red lo reconozca tal como lo recibe el programa de tiempo real | `extraer_dataset.py`, después de `TOMAS` |
| Rutas del proyecto y tamaño 96×96 (antes 21×28); las imágenes se redimensionan al leerlas | El original suponía imágenes ya del mismo tamaño y rutas de otra computadora | Notebook, sección *0. Librerías* (`IMG_H`, `IMG_W`, `preparar_escena()`) |
| Etiqueta según la carpeta de cada imagen | El conteo con `dircount` le ponía la clase equivocada a la primera imagen de cada carpeta | Notebook, sección *1. Leer imágenes* |
| Excluir clases o lugares sin borrar imágenes | Probar qué datos ayudan. Hoy se excluyen `ninguno` (pocas escenas) y el segundo video de tsunami (oleaje de tormenta que confundía tsunami con deslave) | Notebook, sección *0. Librerías* (`CLASES_EXCLUIR`, `LUGARES_EXCLUIR`) |
| Separación por bloques dentro de cada toma | No mezclar cuadros casi iguales entre entrenamiento y prueba | Notebook, sección *5. Train / validación / test* |
| **Peso por clase** | Las clases no tienen la misma cantidad de imágenes | Notebook, sección *9. Peso por clase* |
| 3 bloques convolucionales (antes 1) y **aumento de datos**: volteo, rotación, zoom, desplazamiento, brillo y contraste | Reconocer el desastre en escenas que no vio; con 1 bloque memorizaba las tomas | Notebook, sección *11. Definir la CNN* |
| ***Label smoothing* (0.1)**, **recorte de gradiente** y SGD con *momentum* (ver 1.6) | Que no dé casi 100 % cuando duda y que el entrenamiento no se desestabilice | Notebook, sección *12. Compilar* |
| Guardar primero como **candidato** | Comparar antes de reemplazar el modelo que usa el programa (`REEMPLAZAR_ACTIVO`) | Notebook, sección *14. Guardar el modelo* |
| Clasificar cada 3 cuadros y **promediar las últimas 3 predicciones** | Que el texto no salte de una clase a otra entre cuadros | `4_tiempo_real/desastres_tiempo_real.py` (`cada_desastre`, `suavizado`) |
| **Umbral "No seguro"** (50 %) | No afirmar un desastre cuando la red duda | `desastres_tiempo_real.py` (`umbral`) |
| Saltar cuadros para mantener la velocidad normal del video | Si la red tarda, el video se vería en cámara lenta | `desastres_tiempo_real.py`, inicio del ciclo principal |

### Resultados

| Prueba | Resultado |
|---|---|
| `sin nombre.mp4` en tiempo real (está en el entrenamiento) | 97.8 % de aciertos |
| `Videonuevo.mp4` (no está en el entrenamiento) | 90.3 %. Con el umbral de 50 % responde 94 % del tiempo y acierta 93 % cuando responde |
| Prueba con lugares que la red no vio (4 rondas) | 49 % con *label smoothing*, 39 % sin él |
| La arquitectura mínima de los apuntes, con solo los cambios indispensables | 99.6 % en `sin nombre.mp4` pero 46 % en `Videonuevo.mp4`: memoriza las tomas (sobreajuste) |

Más detalle en `3_cnn_desastres/README.md`.

---

## 4. Limitaciones conocidas

- **Caras:** las otras 4 personas tienen fotos de una sola sesión; con otra luz o en otro lugar pueden fallar. 3 de cada 100 desconocidos todavía reciben un nombre, casi siempre `Alberto`. La cara de perfil solo la reconoce `tiempo_real_mejorado.py`. La cámara necesita enfocar para que Haar encuentre la cara.
- **Desastres:** `Videonuevo.mp4` también se usó para elegir el modelo, así que su 90 % es algo optimista; falta un segundo video de prueba. El terremoto visto desde cámaras de seguridad en interiores no se reconoce, porque en un solo cuadro una oficina temblando se ve igual que una oficina normal. La clase `ninguno` no se usa todavía.
