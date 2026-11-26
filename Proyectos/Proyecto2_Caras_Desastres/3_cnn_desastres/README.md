# 3. CNN de desastres naturales (pendiente)

Falta el código base de Dropbox y el dataset de desastres.

## Cómo encaja con el tiempo real

- La entrada es **video**. `4_tiempo_real/tiempo_real.py` toma el cuadro completo cada `cada_desastre` cuadros, lo pasa a esta CNN y promedia las últimas `suavizado` predicciones. Así el texto en pantalla no salta de una clase a otra entre cuadros.
- Se clasifica **toda la escena**: no hay tracking ni cajas dentro de la imagen.
- El script ya intenta cargar el modelo. Para que lo use, esta parte debe dejar en `../modelos/`:
  - `desastres.keras`: entrada `(alto, ancho, 3)` en RGB con valores en [0, 1].
  - `desastres_clases.json`: lista con los nombres de las clases, en el orden de salida de la red.

## Dataset

Una carpeta por desastre dentro de `dataset/`, por ejemplo `dataset/incendio/`, `dataset/inundacion/`... Como el modelo verá cuadros de video, conviene sacar las imágenes de cuadros de videos (separando unos videos para entrenamiento y otros para prueba) en lugar de solo fotos sueltas.
