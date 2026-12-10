# Marco teórico: las dos CNN del Proyecto 2

**Materia:** Inteligencia Artificial (TecNM)
**Proyecto:** reconocimiento de caras y clasificación de desastres naturales con redes neuronales convolucionales

Este documento explica la teoría detrás de todo lo que hacen los dos notebooks:

| | CNN de caras | CNN de desastres |
|---|---|---|
| Notebook | `2_cnn_caras/CNN_caras.ipynb` | `3_cnn_desastres/CNNriesgo.ipynb` |
| Tarea | Reconocer quién es (5 personas + `desconocido`) | Reconocer qué desastre se ve (deslave, incendio, terremoto, tornado, tsunami) |
| Entrada | Recorte de la cara, 64×64×3 | Escena completa, 96×96×3 |
| Clases | 6 | 5 |
| Imágenes | 7 482 | 6 618 |
| Parámetros | 1 142 726 | 2 453 317 |
| Accuracy en prueba | 98.0 % | 98.7 % (optimista, ver §11.3) |

Las dos redes tienen **la misma arquitectura**. Solo cambian el tamaño de entrada, el número de clases, algunos parámetros del aumento de datos y dos técnicas que solo usa la de desastres (*label smoothing* y recorte de gradiente).

---

## 1. Planteamiento del problema

Los dos problemas son de **clasificación supervisada multiclase de imágenes**:

- **Supervisada:** cada imagen de entrenamiento tiene su respuesta correcta (etiqueta). La etiqueta sale del nombre de la carpeta donde está la imagen.
- **Multiclase:** hay más de dos clases posibles y cada imagen pertenece a **una sola**.
- **Objetivo:** aprender una función $f(\mathbf{x}; \boldsymbol{\theta})$ que reciba una imagen $\mathbf{x}$ y devuelva un vector de probabilidades $\hat{\mathbf{y}}$, una por clase. Los parámetros $\boldsymbol{\theta}$ (pesos y sesgos) se ajustan con los datos.

**Diferencia entre los dos problemas:**

- **Caras:** es reconocimiento de **identidad**. La información está en una región pequeña (la cara), que primero hay que localizar (Haar Cascade, §13). Lo demás de la imagen (fondo, ropa, luz) es ruido que la red **no** debe usar.
- **Desastres:** es clasificación de **escenas**. La información está repartida en toda la imagen (humo, agua, escombros, un embudo de viento), así que se clasifica el cuadro completo.

---

## 2. La imagen digital como tensor

Una imagen a color es un **tensor** de 3 dimensiones: alto × ancho × canales. Cada píxel tiene 3 valores (rojo, verde y azul, **RGB**), enteros de 0 a 255.

- Una cara de entrada: $64 \times 64 \times 3 = 12\,288$ números.
- Una escena: $96 \times 96 \times 3 = 27\,648$ números.
- Un **lote** (*batch*) de imágenes es un tensor de 4 dimensiones: $(N, \text{alto}, \text{ancho}, 3)$. Por ejemplo, `train_X` de caras tiene forma `(6734, 64, 64, 3)`.

Las etiquetas se guardan como un vector de enteros `y` de forma `(N,)`: 0 = Alberto, 1 = Asiatica, etc.

---

## 3. La neurona artificial y la red neuronal

### 3.1 Neurona

Una neurona recibe entradas $x_1, \dots, x_n$, las multiplica por sus **pesos** $w_i$, suma un **sesgo** $b$ y aplica una **función de activación** $\varphi$:

$$
z = \sum_{i=1}^{n} w_i x_i + b = \mathbf{w}^\top \mathbf{x} + b, \qquad a = \varphi(z)
$$

- Los **pesos** dicen qué tanto importa cada entrada.
- El **sesgo** desplaza el punto donde la neurona se activa.
- La **activación** introduce la **no linealidad**: sin ella, cualquier cantidad de capas sería equivalente a una sola transformación lineal, y la red no podría aprender fronteras de decisión complejas.

### 3.2 Red neuronal multicapa (perceptrón multicapa, MLP)

Varias neuronas forman una **capa** y varias capas forman la red. En una capa **densa** (*fully connected*) cada neurona se conecta con **todas** las salidas de la capa anterior:

$$
\mathbf{a}^{(l)} = \varphi\left( \mathbf{W}^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)} \right)
$$

**Problema de usar solo capas densas con imágenes:** si una capa densa conectara la cara de entrada ($12\,288$ valores) con 32 mapas del mismo tamaño ($64 \times 64 \times 32 = 131\,072$ salidas), necesitaría $12\,288 \times 131\,072 \approx 1\,610$ **millones** de pesos. Además, no aprovecharía que los píxeles cercanos están relacionados. Las CNN resuelven las dos cosas.

---

## 4. Redes neuronales convolucionales (CNN)

Una **CNN** es una red neuronal diseñada para datos con estructura de cuadrícula, como las imágenes. Se basa en tres ideas:

1. **Conectividad local:** cada neurona solo mira una región pequeña de la imagen (su **campo receptivo**), por ejemplo 3×3 píxeles.
2. **Pesos compartidos:** el mismo filtro se aplica en todas las posiciones de la imagen. Un detector de bordes sirve igual en la esquina que en el centro.
3. **Jerarquía de características:** las primeras capas detectan cosas simples (bordes, colores) y las siguientes las combinan en patrones cada vez más complejos (texturas → partes → objetos).

Gracias a los pesos compartidos, la primera capa convolucional de las dos redes tiene solo **896 parámetros**, contra los 1 610 millones de la capa densa equivalente.

### 4.1 La operación de convolución

Un **kernel** o **filtro** es una pequeña matriz de pesos (en estas redes, de $3 \times 3 \times C_{\text{entrada}}$). El filtro se desliza por la imagen. En cada posición, se multiplican elemento a elemento los pesos por los valores de la imagen bajo el filtro, y se suman:

$$
Y(i, j, k) = b_k + \sum_{u=0}^{2} \sum_{v=0}^{2} \sum_{c=1}^{C} X(i+u,\, j+v,\, c) \cdot W(u, v, c, k)
$$

donde $k$ es el número de filtro. (Técnicamente, Keras calcula una **correlación cruzada**, pero en aprendizaje profundo se le llama convolución porque los pesos se aprenden y el resultado es equivalente.)

**Ejemplo:** un filtro con pesos

$$
\begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}
$$

da valores altos donde la imagen pasa de oscuro a claro de izquierda a derecha: es un **detector de bordes verticales**. La red no recibe estos filtros a mano: **los aprende** durante el entrenamiento.

### 4.2 Mapas de características

Cada filtro produce un **mapa de características** (*feature map*): una imagen que indica dónde se encontró su patrón. Una capa `Conv2D(32, ...)` tiene 32 filtros y produce 32 mapas, apilados como canales.

En las dos redes, los bloques van de **32 → 64 → 128 filtros**: conforme la imagen se hace más pequeña se usan más filtros, porque se buscan más combinaciones de patrones.

### 4.3 Padding y stride

- **Stride (paso):** cuántos píxeles avanza el filtro en cada movimiento. En las convoluciones de los notebooks es **1** (el valor por defecto).
- **Padding (relleno):** agregar un borde de ceros alrededor de la imagen. Con `padding='same'`, Keras agrega el relleno necesario para que la salida tenga **el mismo alto y ancho** que la entrada.

El tamaño de salida de una convolución es:

$$
n_{\text{salida}} = \left\lfloor \frac{n + 2p - f}{s} \right\rfloor + 1
$$

Con $n = 64$, filtro $f = 3$, relleno $p = 1$ (lo que agrega `'same'`) y paso $s = 1$:
$\lfloor (64 + 2 - 3)/1 \rfloor + 1 = 64$. El tamaño se conserva.

Sin relleno (`padding='valid'`), cada convolución de 3×3 quitaría 2 píxeles de alto y de ancho, y se perdería la información de los bordes.

### 4.4 Número de parámetros de una capa convolucional

$$
\text{parámetros} = (f \times f \times C_{\text{entrada}} + 1) \times K
$$

donde $K$ es el número de filtros y el $+1$ es el sesgo de cada filtro.

| Capa | Cálculo | Parámetros |
|---|---|---|
| Conv2D 1 (32 filtros, entrada RGB) | $(3 \cdot 3 \cdot 3 + 1) \cdot 32$ | 896 |
| Conv2D 2 (64 filtros) | $(3 \cdot 3 \cdot 32 + 1) \cdot 64$ | 18 496 |
| Conv2D 3 (128 filtros) | $(3 \cdot 3 \cdot 64 + 1) \cdot 128$ | 73 856 |

El número de parámetros de las convoluciones **no depende del tamaño de la imagen**: son iguales en las dos redes.

### 4.5 Campo receptivo

El **campo receptivo** de una neurona es la región de la imagen original que influye en ella. Crece con cada capa:

| Después de | Campo receptivo | Distancia entre neuronas vecinas (en píxeles originales) |
|---|---|---|
| Conv 1 (3×3) | 3 × 3 | 1 |
| Pool 1 (2×2) | 4 × 4 | 2 |
| Conv 2 | 8 × 8 | 2 |
| Pool 2 | 10 × 10 | 4 |
| Conv 3 | 18 × 18 | 4 |
| Pool 3 | 22 × 22 | 8 |

Cada neurona del último mapa "ve" 22×22 píxeles: en una cara de 64×64, una zona del tamaño de un ojo con su ceja; en una escena de 96×96, cerca de una cuarta parte del ancho. Después, la capa densa combina todas esas regiones.

---

## 5. Función de activación: LeakyReLU

Después de cada convolución y de la capa densa oculta se aplica **LeakyReLU** con pendiente $\alpha = 0.1$:

$$
\varphi(z) = \begin{cases} z & \text{si } z > 0 \\ \alpha z = 0.1\, z & \text{si } z \le 0 \end{cases}
\qquad
\varphi'(z) = \begin{cases} 1 & \text{si } z > 0 \\ 0.1 & \text{si } z \le 0 \end{cases}
$$

- **Por qué no sigmoide ni tangente hiperbólica:** sus derivadas son muy pequeñas cuando $|z|$ es grande, y al multiplicarse capa tras capa en la retropropagación el gradiente se hace casi cero (**desvanecimiento del gradiente**). La derivada de LeakyReLU nunca es menor que 0.1.
- **Por qué no ReLU normal** ($\max(0, z)$): si una neurona queda siempre con $z < 0$, su gradiente es exactamente 0 y deja de aprender para siempre (**neurona muerta**). LeakyReLU deja pasar un 10 % de los negativos, así que siempre hay gradiente.

En el código, `Conv2D(..., activation='linear')` seguida de `LeakyReLU(negative_slope=0.1)` equivale a una convolución con activación LeakyReLU; se escriben por separado porque así lo hacía el notebook base.

---

## 6. Max pooling (submuestreo)

`MaxPooling2D((2, 2))` divide cada mapa en cuadros de 2×2 y se queda con el **valor máximo** de cada uno. El alto y el ancho se reducen a la mitad; el número de canales no cambia.

$$
Y(i, j, k) = \max_{u, v \in \{0, 1\}} X(2i + u,\, 2j + v,\, k)
$$

Para qué sirve:

1. **Reduce el cálculo y la memoria** de las capas siguientes (64 → 32 → 16 → 8 en caras; 96 → 48 → 24 → 12 en desastres).
2. **Invarianza a pequeños desplazamientos:** si el patrón se mueve un píxel dentro del cuadro, el máximo sigue siendo el mismo.
3. **Aumenta el campo receptivo** de las capas siguientes (tabla de §4.5).

No tiene parámetros que aprender. En la retropropagación, el gradiente solo pasa a la posición que tenía el máximo.

---

## 7. Dropout (regularización)

`Dropout(p)` **apaga al azar** una fracción $p$ de las neuronas en cada paso de entrenamiento (su salida se pone en 0). Las que quedan se multiplican por $1/(1-p)$ para que la suma esperada no cambie (*inverted dropout*).

- Después de cada bloque convolucional: $p = 0.25$.
- Después de la capa densa de 128: $p = 0.5$.
- **Solo actúa al entrenar.** Al predecir (`predict`, `evaluate` o `model(x, training=False)`) no se apaga nada.

**Por qué funciona:** como cualquier neurona puede desaparecer, la red no puede depender de una sola neurona o de una combinación muy específica (co-adaptación). Equivale aproximadamente a entrenar muchas subredes distintas y promediarlas. Es una técnica contra el **sobreajuste** (§11.1).

---

## 8. Flatten, capa densa y softmax

### 8.1 Flatten

Convierte el volumen final en un vector, sin cambiar los valores:

- Caras: $8 \times 8 \times 128 = 8\,192$ valores.
- Desastres: $12 \times 12 \times 128 = 18\,432$ valores.

### 8.2 Capa densa oculta (128 neuronas)

Cada una de las 128 neuronas recibe **todas** las características y aprende una combinación de ellas: por ejemplo, "hay humo arriba **y** naranja abajo" o "ojos de esta forma **y** cejas de esta otra".

$$
\text{parámetros} = (\text{entradas} + 1) \times 128
$$

- Caras: $(8\,192 + 1) \times 128 = 1\,048\,704$.
- Desastres: $(18\,432 + 1) \times 128 = 2\,359\,424$.

**Observación:** esta sola capa tiene el **92 %** de los parámetros de la red de caras y el **96 %** de la de desastres. Por eso la red de desastres, con imágenes más grandes, tiene más del doble de parámetros aunque sus capas convolucionales sean idénticas.

### 8.3 Capa de salida con softmax

La última capa densa tiene **una neurona por clase** (6 en caras, 5 en desastres). Sus salidas $z_k$ (llamadas *logits*) pueden ser cualquier número real. La función **softmax** las convierte en probabilidades:

$$
p_k = \operatorname{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

- Cada $p_k$ está entre 0 y 1.
- Todas suman 1.
- La exponencial agranda las diferencias: el logit más alto se lleva la mayor parte de la probabilidad.

La clase predicha es la de mayor probabilidad, **argmax**:

$$
\hat{c} = \arg\max_k \; p_k
$$

**Limitación importante:** softmax **siempre** reparte el 100 % entre las clases conocidas. Si a la red de caras le llega una persona que no conoce, de todas formas le asigna una de las clases. De ahí sale la clase `desconocido` (§11.5).

---

## 9. Función de pérdida

### 9.1 One-hot encoding

La etiqueta entera se convierte en un vector con un 1 en la posición de la clase correcta y 0 en las demás (`to_categorical`):

$$
\text{clase } 3 \text{ de } 6 \;\longrightarrow\; \mathbf{y} = [0, 0, 0, 1, 0, 0]
$$

Así la etiqueta tiene la misma forma que la salida de softmax y se pueden comparar posición por posición. No se usa el número directamente porque implicaría un orden falso entre clases (que "tornado = 3" está "más cerca" de "tsunami = 4" que de "deslave = 0").

### 9.2 Entropía cruzada categórica

Mide qué tan lejos está la distribución predicha $\mathbf{p}$ de la verdadera $\mathbf{y}$:

$$
L = -\sum_{k=1}^{K} y_k \log p_k
$$

Con one-hot, solo queda el término de la clase correcta $c$: $L = -\log p_c$.

| Probabilidad que da la red a la clase correcta | Pérdida |
|---|---|
| 0.99 | 0.01 |
| 0.90 | 0.11 |
| 0.50 | 0.69 |
| 0.10 | 2.30 |
| 0.01 | 4.61 |

Castiga mucho más equivocarse con seguridad que dudar. La pérdida de un mini-batch es el promedio de las pérdidas de sus imágenes.

**Gradiente:** la combinación softmax + entropía cruzada tiene una derivada muy simple respecto a los logits:

$$
\frac{\partial L}{\partial z_k} = p_k - y_k
$$

Es "lo que predijo menos lo que debía predecir". Por eso esta pareja es la estándar en clasificación.

### 9.3 Peso por clase (`class_weight`)

Las clases no tienen la misma cantidad de imágenes (desbalance). Si no se corrige, la red tiende a favorecer las clases con más ejemplos, porque equivocarse en ellas cuesta más veces. Se multiplica la pérdida de cada imagen por un peso que depende de su clase:

$$
w_k = \frac{N}{K \cdot n_k}, \qquad L = -\,w_c \log p_c
$$

donde $N$ es el total de imágenes de entrenamiento, $K$ el número de clases y $n_k$ las imágenes de la clase $k$. Si todas las clases tuvieran el mismo tamaño, todos los pesos serían 1.

Pesos reales de la red de desastres:

| Clase | Imágenes de entrenamiento | Peso |
|---|---|---|
| deslave | 1 120 | 0.85 |
| incendio | 642 | 1.49 |
| terremoto | 1 022 | 0.94 |
| tornado | 1 139 | 0.84 |
| tsunami | 865 | 1.11 |

Un error en "incendio" cuesta 1.77 veces más que uno en "tornado".

### 9.4 Label smoothing (solo desastres)

En lugar de pedirle a la red 100 % en la clase correcta, se "suaviza" la etiqueta con $\varepsilon = 0.1$:

$$
y_k^{\text{LS}} = (1 - \varepsilon)\, y_k + \frac{\varepsilon}{K}
$$

Con $K = 5$: la clase correcta queda en $0.9 + 0.02 = 0.92$ y cada una de las otras en $0.02$.

Para qué sirve:

- Con etiquetas duras, la red puede bajar la pérdida haciendo los logits cada vez más grandes, hasta dar **99.9 % aun cuando se equivoca** (sobreconfianza).
- Con label smoothing, la confianza de la red se acerca más a su probabilidad real de acertar. Eso permite usar un **umbral** en tiempo real: si la confianza es menor a 50 %, se muestra "No seguro".

**Consecuencia en los resultados:** con etiquetas suavizadas la pérdida **no puede llegar a 0**. Su mínimo es la entropía de la etiqueta suavizada:

$$
L_{\min} = -0.92 \ln 0.92 - 4 \times 0.02 \ln 0.02 \approx 0.39
$$

Por eso la red de desastres termina con pérdida ≈ 0.46 aunque acierte el 98.7 %, mientras que la de caras (sin label smoothing) llega a 0.06. **No** quiere decir que la de desastres sea peor.

---

## 10. Entrenamiento

### 10.1 Las 4 fases (en cada mini-batch)

1. **Forward (propagación hacia adelante):** las imágenes pasan por todas las capas y salen las probabilidades $\mathbf{p}$.
2. **Loss:** se calcula la pérdida $L$ comparando $\mathbf{p}$ con las etiquetas.
3. **Backward (retropropagación, *backpropagation*):** con la **regla de la cadena** se calcula el gradiente $\partial L / \partial \theta$ de cada peso, desde la última capa hasta la primera:

   $$
   \frac{\partial L}{\partial \mathbf{W}^{(l)}} = \frac{\partial L}{\partial \mathbf{a}^{(L)}} \cdot \frac{\partial \mathbf{a}^{(L)}}{\partial \mathbf{a}^{(L-1)}} \cdots \frac{\partial \mathbf{a}^{(l)}}{\partial \mathbf{W}^{(l)}}
   $$

   El gradiente dice cuánto cambiaría la pérdida si se moviera ese peso un poco, y en qué dirección.
4. **Update (actualización):** cada peso se mueve en la dirección **contraria** a su gradiente (§10.2).

TensorFlow calcula los gradientes de forma automática (**diferenciación automática**).

### 10.2 Descenso de gradiente

La pérdida es una "superficie" que depende de todos los pesos. El gradiente apunta hacia donde la pérdida **sube** más rápido, así que se da un paso en sentido contrario:

$$
\theta \leftarrow \theta - \eta \, \nabla_\theta L
$$

donde $\eta$ es la **tasa de aprendizaje** (*learning rate*, $\alpha$ en los apuntes del curso).

- $\eta$ muy pequeña: aprende muy lento (lo que pasaba en el notebook base con $10^{-3}$ sin momentum).
- $\eta$ muy grande: los pasos se pasan del mínimo, la pérdida oscila o diverge.
- En los dos notebooks: $\eta = 0.01$.

### 10.3 SGD con mini-batch

- **Descenso de gradiente por lotes completos:** usa todas las imágenes para cada paso. Es exacto pero lento y no cabe en memoria.
- **Descenso de gradiente estocástico (SGD) con mini-batch:** cada paso usa un grupo pequeño de imágenes. El gradiente es una estimación con ruido, pero mucho más barata, y el ruido ayuda a salir de mínimos locales malos.

| | Caras | Desastres |
|---|---|---|
| Tamaño del mini-batch | 64 | 32 |
| Imágenes de entrenamiento | 6 734 | 4 788 |
| Pasos por época | ⌈6734 / 64⌉ = 106 | ⌈4788 / 32⌉ = 150 |
| Épocas | 20 | 20 |
| Actualizaciones de pesos en total | 2 120 | 3 000 |

Una **época** es una pasada completa por todas las imágenes de entrenamiento. Al inicio de cada época las imágenes se mezclan (`fit` lo hace por defecto).

### 10.4 Momentum

El SGD simple cambia de dirección en cada paso por el ruido del mini-batch. El **momentum** acumula una "velocidad" con los pasos anteriores, como una pelota que rueda cuesta abajo:

$$
\mathbf{v} \leftarrow \mu \, \mathbf{v} - \eta \, \nabla_\theta L, \qquad \theta \leftarrow \theta + \mathbf{v}
$$

con $\mu = 0.9$ en los dos notebooks. Efectos:

- En direcciones donde el gradiente apunta siempre igual, los pasos se suman y el avance es hasta unas 10 veces más rápido ($1 / (1 - 0.9)$).
- En direcciones donde el gradiente cambia de signo (oscila), los pasos se cancelan.

### 10.5 Recorte de gradiente (solo desastres)

Con `clipnorm=1.0`, si la norma del gradiente de un tensor de pesos es mayor que 1, se escala para que mida exactamente 1:

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \frac{1}{\max(1, \lVert \mathbf{g} \rVert)}
$$

La dirección se conserva; solo se limita el tamaño del paso. Evita que un mini-batch raro produzca un paso enorme que desestabilice la red (*explosión del gradiente*). En una prueba sin recorte, la red terminó devolviendo `nan`.

### 10.6 Inicialización de los pesos

Keras inicializa los pesos de `Conv2D` y `Dense` con **Glorot uniforme** (Xavier) y los sesgos en cero:

$$
W \sim \mathcal{U}\!\left(-\sqrt{\tfrac{6}{n_{\text{entrada}} + n_{\text{salida}}}},\; +\sqrt{\tfrac{6}{n_{\text{entrada}} + n_{\text{salida}}}}\right)
$$

Esto mantiene la varianza de las activaciones parecida entre capas al inicio. Si todos los pesos empezaran iguales, todas las neuronas de una capa aprenderían lo mismo (**simetría**).

`keras.utils.set_random_seed(13)` fija la semilla aleatoria: la inicialización, la mezcla y el aumento de datos se repiten igual en cada ejecución (**reproducibilidad**).

### 10.7 Entrenamiento desde cero

Las dos redes se entrenan **desde cero**, sin modelos preentrenados (*transfer learning*). Todos los filtros se aprenden solo con las imágenes del proyecto.

---

## 11. Generalización: que la red funcione con imágenes nuevas

### 11.1 Sobreajuste y subajuste

- **Sobreajuste (*overfitting*):** la red memoriza las imágenes de entrenamiento (incluyendo su ruido) y falla con imágenes nuevas. Se ve cuando la accuracy de entrenamiento sigue subiendo y la de validación se estanca o baja.
- **Subajuste (*underfitting*):** la red no aprende ni siquiera el entrenamiento: pocas épocas, red demasiado pequeña o datos muy difíciles. Las dos curvas se quedan bajas.

Técnicas contra el sobreajuste que se usan en los notebooks: **dropout**, **aumento de datos**, **label smoothing** (desastres) y tener más datos variados (sesiones nuevas, clase desconocido).

### 11.2 Conjuntos de entrenamiento, validación y prueba

| Conjunto | Para qué se usa | ¿Cambia los pesos? |
|---|---|---|
| Entrenamiento | Calcular gradientes y ajustar pesos | Sí |
| Validación | Vigilar el sobreajuste en cada época y comparar decisiones de diseño | No |
| Prueba (test) | Medir el resultado final, una sola vez al final | No |

### 11.3 Separación por bloques y fuga de datos

Las imágenes salen de **cuadros consecutivos de video**, y dos cuadros seguidos son casi iguales. Si se separaran al azar (`train_test_split`), casi la misma imagen quedaría en entrenamiento y en prueba. La red "acertaría" la prueba porque ya la vio: es **fuga de datos** (*data leakage*) y la accuracy saldría inflada.

- **Caras:** de cada persona y de cada sesión, en orden de captura, el primer 70 % es entrenamiento, el siguiente 15 % validación y el último 15 % prueba. Las imágenes de prueba están separadas en el tiempo de las de entrenamiento.
- **Desastres:** dentro de cada toma de video, de cada 7 cuadros seguidos, 5 van a entrenamiento, 1 a validación y 1 a prueba. Así todas las tomas están en los tres conjuntos, pero los cuadros de prueba son **vecinos** de los de entrenamiento.

Por eso el 98.7 % de desastres es **optimista**: mide qué tan bien aprendió **estos** videos, que era el objetivo (reconocer el video `sin nombre.mp4`). Con lugares que la red nunca vio, el acierto fue de **59 %**. Esta diferencia es un buen ejemplo de por qué la forma de separar los datos importa tanto como la red.

### 11.4 Aprendizaje por atajos (*shortcut learning*)

Una red aprende **cualquier** patrón que le sirva para bajar la pérdida, aunque no sea el que nosotros queremos. En el proyecto aparecieron dos atajos:

1. **El fondo en lugar de la cara.** Cada persona se grabó con un fondo distinto. Con el recorte del 80 % central, la red reconocía el fondo: en una prueba donde se pegó la cara de una persona sobre el fondo de otra, respondía el dueño del **fondo** el 78 % de las veces. Con el **recorte del 60 % central** (casi sin fondo), responde el dueño de la **cara** el 80.3 % y el del fondo solo el 6.2 %.
2. **"Oscuro = Alberto".** Solo Alberto tenía fotos con poca luz, así que la oscuridad se volvía una pista de identidad. Se agregaron **copias oscurecidas** (multiplicando los píxeles por un factor entre 0.45 y 0.8) de un tercio de las fotos originales de **todas** las personas, solo en entrenamiento (1 498 copias). La red dejó de decir "Alberto" en fotos oscuras de otras personas: de 12.6 % a 0 %.

La regla general: si una característica irrelevante está correlacionada con la clase en los datos de entrenamiento, hay que romper esa correlación (cambiando los datos, recortando o aumentando).

### 11.5 Reconocimiento en conjunto abierto: la clase `desconocido`

La red de caras se usa con una cámara donde puede aparecer **cualquier persona**, pero softmax solo conoce las clases de entrenamiento (supuesto de **conjunto cerrado**). Sin una clase para "nadie conocido", la red le ponía nombre con más de 70 % de confianza al 85 % de las caras desconocidas.

Solución: una sexta clase `desconocido` con 2 000 caras del conjunto público **LFW** (*Labeled Faces in the Wild*), una por persona. Así la red aprende la frontera entre "estas 5 personas" y "cualquier otra cara". Con ella, solo el 4 % de las caras nunca vistas recibe un nombre. Además, en tiempo real se exige un **umbral** de confianza de 70 % (§13.3).

### 11.6 Preprocesamiento igual en entrenamiento y en uso

`comun.py` define `preparar_cara()` y el notebook de desastres define `preparar_escena()`. Los programas de tiempo real usan **el mismo preprocesamiento**. Si la imagen que llega al usar la red se prepara distinto a como se preparó al entrenar (otro tamaño, otro recorte, BGR en lugar de RGB, sin dividir entre 255), los datos cambian de distribución (***domain shift***) y la red falla aunque su accuracy de prueba sea alta.

---

## 12. Preprocesamiento y aumento de datos

### 12.1 Redimensionamiento

Una CNN con capa densa necesita entradas de **tamaño fijo**, porque el número de entradas de la capa densa depende del tamaño de la imagen. Se usa `cv.resize` con `INTER_AREA`, el método recomendado para **reducir** imágenes, porque promedia los píxeles y evita el *aliasing*.

- **Caras:** recorte de Haar → 200×200 → recorte del 60 % central (120×120) → 64×64.
- **Desastres:** cuadro completo → 96×96. Se usó un tamaño mayor porque las escenas tienen detalles repartidos por toda la imagen.

### 12.2 Normalización

Se dividen los píxeles entre 255 para que queden en $[0, 1]$:

$$
x' = \frac{x}{255}
$$

Con valores de 0 a 255, los productos $w \cdot x$ serían muy grandes al inicio, los gradientes también, y la tasa de aprendizaje adecuada para una capa no serviría para otra. Con valores pequeños y en una escala común, el descenso de gradiente es más estable.

### 12.3 Aumento de datos (*data augmentation*)

Son capas al inicio de la red que, **solo al entrenar**, transforman cada imagen al azar. Cada época la red ve versiones distintas de las mismas fotos, como si hubiera más datos. Al predecir, estas capas no hacen nada.

| Capa | Caras | Desastres | Qué enseña a ignorar |
|---|---|---|---|
| `RandomFlip('horizontal')` | 50 % volteo | 50 % volteo | Lado izquierdo / derecho |
| `RandomRotation` | ±18° (0.05 × 360°) | ±18° | Cabeza o cámara inclinada |
| `RandomZoom` | ±10 % | de 35 % más cerca a 25 % más lejos | Distancia a la cámara |
| `RandomTranslation` | — | ±10 % | Posición del objeto en el cuadro |
| `RandomBrightness` | ±0.2 | ±0.2 | Iluminación |
| `RandomContrast` | factor 0.8 a 1.2 | factor 0.7 a 1.3 | Contraste de la cámara |

No se usa volteo vertical: una cara o un paisaje de cabeza no aparecen en la realidad, y la red perdería capacidad aprendiendo casos imposibles.

Las **copias oscurecidas** de caras (§11.4) también son aumento de datos, pero hechas antes del entrenamiento y con un propósito específico.

---

## 13. Uso en tiempo real

### 13.1 Detección de caras con Haar Cascade (Viola–Jones)

La CNN de caras **clasifica** una cara, pero no la **encuentra** en la imagen. Para eso se usa el detector de **Viola y Jones** (2001) de OpenCV, que **no es una red neuronal**:

1. **Características tipo Haar:** rectángulos blancos y negros adyacentes. Cada característica es la diferencia entre la suma de los píxeles bajo la zona blanca y bajo la zona negra. Por ejemplo, la zona de los ojos suele ser más oscura que la de las mejillas.
2. **Imagen integral:** una tabla donde cada posición guarda la suma de todos los píxeles arriba y a la izquierda. Con ella, la suma de cualquier rectángulo se calcula con 4 operaciones, sin importar su tamaño.
3. **AdaBoost:** de cientos de miles de características posibles, selecciona las pocas más útiles y las combina en clasificadores fuertes.
4. **Cascada:** etapas cada vez más estrictas. Una ventana que falla una etapa se descarta de inmediato. La mayoría de las ventanas (que no son caras) se descartan en las primeras etapas y por eso es muy rápido.

Parámetros usados (`comun.py`): archivo `haarcascade_frontalface_alt.xml`, `scaleFactor = 1.3` (en cada escala la ventana crece 30 %, para encontrar caras de distintos tamaños) y `minNeighbors = 5` (una cara se acepta si al menos 5 ventanas cercanas la detectaron, lo que reduce falsos positivos). Funciona en escala de grises y sobre todo con caras de frente. La versión mejorada usa `scaleFactor = 1.1` (más lento, pero encuentra más caras) y, si no encuentra ninguna, también la busca girada ±15° y ±30° y con el clasificador de perfil.

**Flujo completo de caras:** cámara → Haar encuentra la cara → `preparar_cara` → CNN → softmax → nombre o "desconocido".

### 13.2 Flujo de desastres

No hay detección: cada 3 cuadros se reduce la escena completa a 96×96, se normaliza y se clasifica.

### 13.3 Umbral de confianza

La clase con mayor probabilidad solo se muestra si esa probabilidad supera un **umbral**:

- **Caras:** 70 %. Si no lo supera, o si la clase es `desconocido`, se dibuja "desconocido".
- **Desastres:** 50 %. Si no lo supera, se muestra "No seguro". El umbral es más bajo porque, con label smoothing, la red no da probabilidades cercanas a 100 %.

Un umbral más alto da menos errores, pero más casos sin respuesta: es el balance entre **precisión** y **cobertura**.

### 13.4 Promedio en el tiempo

Un video cambia poco de un cuadro al siguiente, pero la predicción de la red puede saltar entre clases (el nombre "parpadea"). Se promedian las probabilidades de las últimas $M$ predicciones (**media móvil**):

$$
\bar{\mathbf{p}}_t = \frac{1}{M} \sum_{i=0}^{M-1} \mathbf{p}_{t-i}
$$

y el argmax y el umbral se aplican sobre $\bar{\mathbf{p}}_t$. Se usa $M = 3$ en desastres y $M = 5$ en la versión mejorada de caras. Un error aislado en un cuadro ya no cambia la respuesta.

### 13.5 Corrección de brillo (versión mejorada de caras)

`tiempo_real_mejorado.py` tiene una **corrección gamma** para las caras demasiado oscuras o claras: estira el contraste y lleva el brillo medio al de las caras del entrenamiento (0.52):

$$
x' = x^{\gamma}, \qquad \gamma = \frac{\ln 0.52}{\ln \bar{x}}
$$

La idea era reducir la diferencia entre los datos de entrenamiento y los de uso (§11.6) **en el momento de usar la red**. Está **desactivada** (`usar_ajuste_luz = False`) desde que la red se entrenó con fotos de poca luz (sesiones nuevas y copias oscurecidas): con fotos de Alberto no vistas, sin ajuste lo reconoce el 90 % y con ajuste solo el 68 %. Lección: es mejor que la red **aprenda** la variación con datos de entrenamiento variados que corregir la imagen a mano después, porque la corrección produce imágenes que la red nunca vio.

---

## 14. Evaluación

### 14.1 Matriz de confusión

Tabla donde la fila es la clase **real** y la columna la **predicha**. La diagonal son los aciertos; fuera de la diagonal, qué clase se confunde con cuál.

**Caras** (1 126 imágenes de prueba):

| Real \ Predicho | Alberto | Asiatica | desconocido | El Guero | Morena | Viejito |
|---|---|---|---|---|---|---|
| **Alberto** | **239** | 0 | 4 | 0 | 0 | 0 |
| **Asiatica** | 0 | **173** | 0 | 0 | 0 | 0 |
| **desconocido** | 9 | 1 | **284** | 4 | 2 | 0 |
| **El Guero** | 1 | 0 | 0 | **140** | 0 | 0 |
| **Morena** | 1 | 0 | 0 | 0 | **150** | 0 |
| **Viejito** | 0 | 0 | 0 | 0 | 0 | **118** |

La mayoría de los errores son entre `desconocido` y alguna persona, sobre todo Alberto: es la frontera más difícil, porque `desconocido` incluye miles de caras distintas.

**Desastres** (910 imágenes de prueba):

| Real \ Predicho | deslave | incendio | terremoto | tornado | tsunami |
|---|---|---|---|---|---|
| **deslave** | **211** | 0 | 0 | 1 | 1 |
| **incendio** | 0 | **121** | 0 | 0 | 0 |
| **terremoto** | 0 | 0 | **189** | 8 | 0 |
| **tornado** | 0 | 0 | 0 | **220** | 0 |
| **tsunami** | 0 | 0 | 0 | 2 | **157** |

La confusión principal es terremoto → tornado (8 imágenes): las dos clases tienen escombros, polvo y cielo gris.

### 14.2 Métricas

Para cada clase, con **VP** (verdaderos positivos), **FP** (falsos positivos) y **FN** (falsos negativos):

$$
\text{Precision} = \frac{VP}{VP + FP} \qquad
\text{Recall} = \frac{VP}{VP + FN} \qquad
F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

$$
\text{Accuracy} = \frac{\text{aciertos}}{\text{total}}
$$

- **Precision:** de las veces que la red dijo "clase X", ¿cuántas era X? (Se lee en la **columna**.)
- **Recall (sensibilidad):** de todas las X reales, ¿cuántas encontró? (Se lee en la **fila**.)
- **F1:** media armónica de las dos. Si una de las dos es baja, el F1 es bajo.
- **Accuracy:** aciertos sobre el total. Puede engañar si hay clases muy desbalanceadas; por eso se reportan también las otras métricas por clase.

Ejemplos con los números reales:

- Precision de Alberto: $239 / (239 + 9 + 1 + 1) = 239/250 = 0.96$. En 10 caras la red dijo "Alberto" y no lo era.
- Recall de `desconocido`: $284 / 300 = 0.95$. Al 5 % de los desconocidos les puso nombre.
- Recall de terremoto: $189 / 197 = 0.96$.
- Precision de tornado: $220 / (220 + 1 + 8 + 2) = 220/231 = 0.95$.

En `classification_report`:

- **macro avg:** promedio simple entre clases (todas valen igual).
- **weighted avg:** promedio ponderado por el número de imágenes de cada clase (*support*).

### 14.3 Curvas de aprendizaje

Se grafican la accuracy y la pérdida de entrenamiento y de validación por época:

| Patrón | Diagnóstico |
|---|---|
| Las dos suben juntas | Aprendizaje correcto |
| Entrenamiento sube, validación se estanca o baja | Sobreajuste |
| Las dos se quedan bajas | Subajuste |

**Por qué la validación sale más alta que el entrenamiento en las primeras épocas** (por ejemplo, época 1 de caras: 28.6 % contra 76.2 %):

1. Al entrenar están activos el **dropout** y el **aumento de datos**, que hacen la tarea más difícil; al validar, no.
2. La accuracy de entrenamiento es el **promedio de toda la época**, mientras los pesos todavía mejoraban; la de validación se mide con los pesos del **final** de la época.

No es un error: es normal con estas técnicas de regularización.

### 14.4 Pruebas adicionales que hace el proyecto

La accuracy no basta para saber si la red aprendió lo correcto. Además se hicieron:

- **Prueba de cara sobre fondo ajeno** (caras): comprueba que la red mira la cara y no el fondo (§11.4).
- **Prueba con caras nunca vistas** (caras): mide cuántas reciben nombre (§11.5).
- **Prueba con lugares no vistos** (desastres): mide la generalización real, 59 % (§11.3).

---

## 15. Arquitecturas completas

### 15.1 CNN de caras (entrada 64×64×3, 6 clases)

| # | Capa | Salida | Parámetros |
|---|---|---|---|
| — | Aumento de datos (5 capas) | 64 × 64 × 3 | 0 |
| 1 | Conv2D 32, 3×3, same + LeakyReLU | 64 × 64 × 32 | 896 |
| | MaxPooling 2×2 + Dropout 0.25 | 32 × 32 × 32 | 0 |
| 2 | Conv2D 64, 3×3, same + LeakyReLU | 32 × 32 × 64 | 18 496 |
| | MaxPooling 2×2 + Dropout 0.25 | 16 × 16 × 64 | 0 |
| 3 | Conv2D 128, 3×3, same + LeakyReLU | 16 × 16 × 128 | 73 856 |
| | MaxPooling 2×2 + Dropout 0.25 | 8 × 8 × 128 | 0 |
| | Flatten | 8 192 | 0 |
| 4 | Dense 128 + LeakyReLU + Dropout 0.5 | 128 | 1 048 704 |
| 5 | Dense 6 + softmax | 6 | 774 |
| | **Total** | | **1 142 726** |

### 15.2 CNN de desastres (entrada 96×96×3, 5 clases)

| # | Capa | Salida | Parámetros |
|---|---|---|---|
| — | Aumento de datos (6 capas) | 96 × 96 × 3 | 0 |
| 1 | Conv2D 32, 3×3, same + LeakyReLU | 96 × 96 × 32 | 896 |
| | MaxPooling 2×2 + Dropout 0.25 | 48 × 48 × 32 | 0 |
| 2 | Conv2D 64, 3×3, same + LeakyReLU | 48 × 48 × 64 | 18 496 |
| | MaxPooling 2×2 + Dropout 0.25 | 24 × 24 × 64 | 0 |
| 3 | Conv2D 128, 3×3, same + LeakyReLU | 24 × 24 × 128 | 73 856 |
| | MaxPooling 2×2 + Dropout 0.25 | 12 × 12 × 128 | 0 |
| | Flatten | 18 432 | 0 |
| 4 | Dense 128 + LeakyReLU + Dropout 0.5 | 128 | 2 359 424 |
| 5 | Dense 5 + softmax | 5 | 645 |
| | **Total** | | **2 453 317** |

### 15.3 Configuración de entrenamiento

| | Caras | Desastres |
|---|---|---|
| Pérdida | Entropía cruzada categórica | Entropía cruzada categórica con label smoothing 0.1 |
| Optimizador | SGD, η = 0.01, momentum 0.9 | SGD, η = 0.01, momentum 0.9, clipnorm 1.0 |
| Mini-batch | 64 | 32 |
| Épocas | 20 | 20 |
| Peso por clase | Sí | Sí |
| Separación | Bloques 70 / 15 / 15 por persona y sesión | 5 / 1 / 1 de cada 7 cuadros por toma |
| Datos extra | Sesiones nuevas, copias oscurecidas, clase desconocido (LFW) | Se excluyeron la clase `ninguno` y 7 tomas de tsunami que se confundían con deslave |
| Test loss / accuracy | 0.060 / 98.0 % | 0.461 / 98.7 % |

---

## 16. Preguntas de repaso

1. ¿Por qué una CNN necesita muchos menos parámetros que una red densa para procesar imágenes? (§3.2, §4)
2. Calcula los parámetros de una capa `Conv2D(64, (3, 3))` cuya entrada tiene 32 canales. (§4.4: 18 496)
3. ¿Qué tamaño tiene la salida de una convolución 3×3 con `padding='same'` y stride 1 sobre una imagen de 48×48? ¿Y después de un max pooling 2×2? (§4.3, §6: 48×48 y 24×24)
4. ¿Qué problema resuelve LeakyReLU respecto a ReLU y a la sigmoide? (§5)
5. ¿Por qué el dropout no se aplica al predecir? (§7)
6. ¿Por qué softmax necesita una clase `desconocido` cuando la cámara puede ver a cualquier persona? (§8.3, §11.5)
7. Si la red da 0.5 de probabilidad a la clase correcta, ¿cuánto vale la entropía cruzada? (§9.2: 0.69)
8. ¿Por qué la pérdida de la red de desastres no baja de 0.39? (§9.4)
9. Explica las 4 fases del entrenamiento y qué hace el momentum. (§10)
10. ¿Por qué no se separan los datos al azar cuando vienen de video? (§11.3)
11. ¿Cómo se comprobó que la red de caras mira la cara y no el fondo? (§11.4, §14.4)
12. Con la matriz de confusión de desastres, calcula precision y recall de tornado. (§14.2)
13. ¿Por qué la accuracy de validación puede ser mayor que la de entrenamiento? (§14.3)

---

## Referencias

- Goodfellow, I., Bengio, Y. y Courville, A. (2016). *Deep Learning*. MIT Press. Caps. 6 (redes profundas), 7 (regularización), 8 (optimización) y 9 (redes convolucionales).
- LeCun, Y., Bottou, L., Bengio, Y. y Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11).
- Viola, P. y Jones, M. (2001). Rapid object detection using a boosted cascade of simple features. *CVPR*.
- Maas, A., Hannun, A. y Ng, A. (2013). Rectifier nonlinearities improve neural network acoustic models. *ICML Workshop* (LeakyReLU).
- Srivastava, N. et al. (2014). Dropout: a simple way to prevent neural networks from overfitting. *JMLR*, 15.
- Glorot, X. y Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*.
- Szegedy, C. et al. (2016). Rethinking the Inception architecture for computer vision. *CVPR* (label smoothing).
- Huang, G. B. et al. (2007). *Labeled Faces in the Wild*. University of Massachusetts, Amherst, reporte técnico 07-49.
- Chollet, F. (2021). *Deep Learning with Python*, 2.ª ed. Manning.
- Apuntes del curso: [Redes Neuronales y Backpropagation](https://ealcaraz85.github.io/IA.io/#org148604f) · [Descenso por Gradiente](https://ealcaraz85.github.io/IA.io/#org2da32fa) · [Redes Neuronales Convolucionales](https://ealcaraz85.github.io/IA.io/#org84f0ba4) · [Métricas de Evaluación](https://ealcaraz85.github.io/IA.io/#org2921936) · [Haarcascades](https://ealcaraz85.github.io/IA.io/#org271514d)
