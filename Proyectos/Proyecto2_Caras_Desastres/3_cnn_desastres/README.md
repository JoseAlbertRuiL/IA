# 3. CNN de desastres naturales

- `extraer_dataset.py`: saca cuadros de los videos a `dataset/<clase>/` (carpeta ignorada por git). Para agregar un video, añade una línea en `VIDEOS` y sus tramos en `TOMAS`.
- `CNNriesgo.ipynb`: entrena la CNN y guarda `../modelos/desastres.keras` y `desastres_clases.json`. Solo usa CNN, sin modelos preentrenados.
- `../4_tiempo_real/desastres_tiempo_real.py` carga ese modelo: clasifica la escena completa cada 3 cuadros y promedia las últimas 3 predicciones.

Clases: deslave, incendio, terremoto, tornado y tsunami.

## Objetivo y resultados

El modelo se entrena para decir en tiempo real qué desastre ocurre en `sin nombre.mp4`. **Ese video está en el entrenamiento**, recortado y completo, junto con los demás videos.

| Prueba | Resultado |
|---|---|
| Tiempo real sobre `sin nombre.mp4` completo (video de entrenamiento) | 99.6 % de los cuadros; los errores son el retraso de medio segundo o menos al cambiar de escena |
| Test del notebook (cuadros vecinos a los de entrenamiento) | 97 % |
| Lugares no vistos, misma red entrenada sin ellos (34 lugares, sin terremoto) | 59 % de las imágenes, 22 de 34 lugares |

Las dos primeras filas no miden videos nuevos; la tercera sí. Terremoto no se ha medido con lugares no vistos, porque solo hay un video.
