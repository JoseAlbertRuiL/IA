# Proyectos

Tres proyectos: un juego de esquivar pelotas controlado por modelos de IA, reconocimiento de caras y desastres naturales en video, y generación de imágenes a partir de texto con fine-tuning.

| # | Proyecto | Carpeta |
|---|---|---|
| 1 | Juego de esquivar pelotas | `Proyecto1_Juego/` |
| 2 | Caras y desastres naturales en tiempo real | `Proyecto2_Caras_Desastres/` |
| 3 | Texto a imagen con fine-tuning | pendiente |

---

## Proyecto 1. Juego de esquivar pelotas

### Objetivo

Un juego en el que el jugador **esquiva las 2 pelotas y el perseguidor que ya trae el código base**. Se va a **ajustar ("tunear")** un código existente sin cambiar la estructura del juego.

### Modos de juego

| Modo | Descripción |
|---|---|
| **Manual** | Juega la persona. |
| **Árbol de decisión** | Juega un modelo de árbol de decisión. |
| **Red neuronal multicapa (MLP)** | Juega una red neuronal multicapa. |

- Entre los modos automáticos **solo cambia el modelo**; el resto del juego es el mismo.

### Recursos

- **Código base del juego (Teams):** recibido el 2026-11-24 y copiado a `Proyecto1_Juego/` (`juego_pygame_esquivar_centro.py` + `assets/`). El original sigue en `C:\Users\jarlj\Downloads\proyectoJuego\`.
  - Es un cascarón en pygame: 2 pelotas que rebotan + 1 perseguidor rojo, movimiento en 8 direcciones (9 acciones).
  - El modo manual registra datos por frame y los exporta a `datos_esquivar.csv` (posición relativa y velocidad de cada pelota, posición relativa del perseguidor, posición del jugador y acción).
  - **Modos de entrenamiento (hechos el 2026-11-26, con scikit-learn):** `entrenar_arbol()` (`DecisionTreeClassifier`) y `entrenar_mlp()` (`StandardScaler` + `MLPClassifier` con 2 capas ocultas de 64 y 32). Los dos aprenden de los datos del modo Manual (o de `datos_esquivar.csv` si no hay datos en memoria) y juegan con `decision_auto()`.
  - Menú: `T` entrena el árbol, `N` entrena la MLP, `A` juega en Auto con el árbol y `R` juega en Auto con la MLP. El menú compara los dos modelos: precisión de prueba y de entrenamiento, y golpes por frames jugados en Auto.
  - **Mejoras para imitar mejor al jugador (2026-11-26):** los dos modelos reciben variables extra (distancia y dirección a cada peligro, si la pelota se acerca, distancia a las paredes) y se entrenan con los datos reflejados en espejo (×4). La prueba se hace con el último 20 % de los frames. El árbol elige su profundidad y tamaño de hoja con `GridSearchCV`, y la MLP entrena 150 épocas. El entrenamiento corre en otro hilo para no congelar la ventana. Con un jugador simulado, el acierto en frames nuevos (los últimos 20 %) subió de 43 % a 69 % con el árbol y de 37 % a 54 % con la MLP. Los golpes en Auto bajaron poco (en 16 000 frames: de 82 a 77 con el árbol y de 70 a 63 con la MLP; el jugador simulado recibe 48), una diferencia que puede ser azar.
  - `juego_pygame_esquivar_centro_comentado.py`: copia con el mismo código y comentarios que explican los dos modos de entrenamiento.
  - **Ajustes (2026-12-07):** el menú ya no usa un núcleo del procesador al 100 %, los modelos calculan la distancia a las paredes con el tamaño actual de la pantalla (antes, al cambiar a pantalla completa después de entrenar, la calculaban con el tamaño viejo) y se corrigió un comentario sobre las épocas de la MLP. Además, cada modelo entrenado se guarda en `Proyecto1_Juego/modelos/` (`arbol.joblib`, `mlp.joblib`) y se carga solo al abrir el juego, así que se puede ir directo a A o R. La tecla M ya no borra los modelos, solo los datos de juego.
---

## Proyecto 2. Caras y desastres naturales en tiempo real

### Objetivo

Recorrer un video **en tiempo real** para:

1. Detectar e identificar **5 caras** (5 personas).
2. Indicar **qué desastre natural está ocurriendo** en la escena.

### Componentes

| Componente | Función |
|---|---|
| **Haar Cascade** | Detecta y **recorta** los rostros de cada frame. |
| **CNN de rostros** | Toma una CNN y **modifica sus capas** para que identifique a cuál de las 5 personas pertenece cada rostro recortado. |
| **CNN de desastres** | Red **convolucional** que recibe una imagen y devuelve la **clase** (el tipo de desastre) a la que pertenece. |

### Clasificación de la catástrofe

- La entrada también es **video**: según lo que se va reproduciendo, el modelo dice qué desastre está ocurriendo.
- La clasificación se hace sobre **toda la escena**: "toda esta escena pertenece a esta catástrofe".
- **No** se hace tracking ni detección por regiones del desastre dentro de la imagen. Se asigna una sola etiqueta al frame o a la escena.

### Flujo propuesto

```
Video (frame a frame)
   ├── Haar Cascade → recorte de rostros → CNN de rostros → nombre de la persona (1 de 5)
   └── Frame completo → CNN de desastres → tipo de desastre
   → Mostrar resultados sobre el video en tiempo real
```

### Recursos

- **CNN de desastres:** `3_cnn_desastres/CNNriesgo.ipynb`, adaptado del `CNNriesgo.ipynb` recibido el 2026-11-29. Solo CNN, sin otros modelos. Objetivo: decir en tiempo real el desastre en `sin nombre.mp4`.
- Todo el proyecto está en `Proyecto2_Caras_Desastres/` (ver su `README.md`). La parte de caras está terminada: captura con Haar, CNN entrenada y script de tiempo real. La CNN de desastres está lista (modelo del 2026-12-06): 97.8 % en `sin nombre.mp4` y 90 % en `Videonuevo.mp4`, que no está en el entrenamiento.
- La CNN parte de `Clases/CNN_Sportimages/CNN.ipynb`.

---

## Proyecto 3. Texto a imagen con fine-tuning

### Objetivo

Generar imágenes a partir de texto haciendo **fine-tuning** de modelos ya existentes.

### Pendiente por definir

- Qué modelo base se va a usar.
- Qué dataset o estilo de imágenes se usará para el fine-tuning.
- Cómo se va a evaluar el resultado.
