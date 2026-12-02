"""Desastres en tiempo real: la CNN dice que desastre ocurre en cada escena del video.

Se clasifica la escena completa (sin tracking ni deteccion de caras).
ESC para salir.
"""
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from comun import CLASES_DESASTRES, MODELO_DESASTRES, reducir

import keras

fuente = r'C:\Users\jarlj\Downloads\sin nombre.mp4'   # 0 = camara
cada_desastre = 3   # clasificar la escena cada N cuadros
suavizado = 3       # promedio de las ultimas N predicciones
umbral = 0.80       # PROVISIONAL: debajo de esta confianza se muestra "No seguro"
ancho_ventana = 1280

NARANJA, VERDE, GRIS = (0, 165, 255), (80, 200, 80), (170, 170, 170)

if not MODELO_DESASTRES.is_file():
    raise SystemExit('Falta modelos/desastres.keras: ejecuta antes 3_cnn_desastres/CNNriesgo.ipynb')
desastres_model = keras.models.load_model(MODELO_DESASTRES)
desastres = json.loads(CLASES_DESASTRES.read_text(encoding='utf-8'))
alto_d, ancho_d = desastres_model.input_shape[1:3]
historial = deque(maxlen=suavizado)

NOMBRE_VENTANA = 'Desastres en tiempo real'
cap = cv.VideoCapture(fuente)
cuadro = 0
leidos = 0
texto, color_texto = '', NARANJA
try:
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir la camara o el video')
    # Para que un video vaya a su velocidad normal se saltan cuadros si el
    # programa se atrasa y se espera si va adelantado.
    es_video = not isinstance(fuente, int)
    fps = cap.get(cv.CAP_PROP_FPS) or 30
    inicio = time.perf_counter()
    while True:
        if es_video:
            debido = int((time.perf_counter() - inicio) * fps)
            if debido - leidos > 2 * fps:   # hubo una pausa larga: seguir donde iba
                inicio = time.perf_counter() - leidos / fps
                debido = leidos
            while leidos < debido and cap.grab():
                leidos += 1
            if leidos > debido:
                time.sleep((leidos - debido) / fps)
        ret, frame = cap.read()
        if not ret:
            break
        leidos += 1
        cuadro += 1

        # --- La CNN clasifica toda la escena ---
        if cuadro % cada_desastre == 1:
            rgb = cv.cvtColor(reducir(frame), cv.COLOR_BGR2RGB)   # se entreno con RGB
            escena = cv.resize(rgb, (ancho_d, alto_d), interpolation=cv.INTER_AREA)
            # llamada directa: mas rapida que predict() para una sola imagen
            historial.append(desastres_model(escena[None].astype('float32') / 255.,
                                             training=False).numpy()[0])
            media = np.mean(historial, axis=0)
            i = int(np.argmax(media))
            if media[i] < umbral:   # la red duda: mejor no afirmar nada
                texto, color_texto = f'No seguro ({desastres[i]} {media[i]:.0%})', GRIS
            elif desastres[i] == 'ninguno':
                texto, color_texto = f'Sin desastre {media[i]:.0%}', VERDE
            else:
                texto, color_texto = f'Desastre: {desastres[i]} {media[i]:.0%}', NARANJA

        # --- Mostrar: texto con contorno negro para que se lea en cualquier fondo ---
        alto, ancho = frame.shape[:2]
        vista = cv.resize(frame, (ancho_ventana, round(alto * ancho_ventana / ancho)))
        for color, grosor in (((0, 0, 0), 7), (color_texto, 2)):
            cv.putText(vista, texto, (20, 50), cv.FONT_HERSHEY_SIMPLEX, 1.3, color, grosor, cv.LINE_AA)
        cv.imshow(NOMBRE_VENTANA, vista)
        if cv.waitKey(1) == 27:  # ESC
            break
finally:
    cap.release()
    cv.destroyAllWindows()
