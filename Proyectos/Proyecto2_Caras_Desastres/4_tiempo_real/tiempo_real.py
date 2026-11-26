"""Proyecto 2 en tiempo real: caras (Haar + CNN) y desastre de la escena (CNN).

Mismo bucle que 1_captura_caras/haarcascade.py, pero en lugar de guardar
recortes, cada cara se pasa a la CNN y se escribe el nombre sobre el video.
Si existe modelos/desastres.keras, tambien se clasifica la escena completa.
"""
import json
import sys
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from comun import (CLASES_CARAS, CLASES_DESASTRES, HAAR_ESCALA, HAAR_VECINOS,
                   MODELO_CARAS, MODELO_DESASTRES, cargar_haar, preparar_cara, reducir)

import keras  # despues de comun para que el error de rutas salga primero

fuente = 0          # 0 = camara; para video: r'C:\Videos\prueba.mp4'
umbral = 0.70       # confianza minima
cada_desastre = 5   # clasificar la escena cada N cuadros (es mas costoso)
suavizado = 10      # promedio de las ultimas N predicciones de escena

if not MODELO_CARAS.is_file():
    raise SystemExit('Falta modelos/caras.keras: ejecuta antes 2_cnn_caras/CNN_caras.ipynb')
caras_model = keras.models.load_model(MODELO_CARAS)
personas = json.loads(CLASES_CARAS.read_text(encoding='utf-8'))

desastres_model = None
if MODELO_DESASTRES.is_file():
    desastres_model = keras.models.load_model(MODELO_DESASTRES)
    desastres = json.loads(CLASES_DESASTRES.read_text(encoding='utf-8'))
    alto_d, ancho_d = desastres_model.input_shape[1:3]
    historial = deque(maxlen=suavizado)
else:
    print('Sin modelos/desastres.keras: solo se reconocen caras.')

rostro = cargar_haar()
cuadro = 0
texto_desastre = ''
cap = cv.VideoCapture(fuente)
try:
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir la camara o el video')
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = reducir(frame)
        cuadro += 1
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)  # la CNN se entreno con RGB

        # --- Caras: Haar recorta, la CNN dice quien es ---
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        rostros = rostro.detectMultiScale(gray, HAAR_ESCALA, HAAR_VECINOS)
        if len(rostros) > 0:
            lote = np.array([preparar_cara(rgb[y:y+h, x:x+w]) for x, y, w, h in rostros])
            probs = caras_model.predict(lote, verbose=0)
            for (x, y, w, h), p in zip(rostros, probs):
                i = int(np.argmax(p))
                conocido = p[i] >= umbral
                nombre = f'{personas[i]} {p[i]:.0%}' if conocido else 'desconocido'
                color = (0, 255, 0) if conocido else (0, 0, 255)
                cv.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv.putText(frame, nombre, (x, max(y - 8, 15)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # --- Desastre: toda la escena pertenece a una clase (sin tracking) ---
        if desastres_model is not None and cuadro % cada_desastre == 0:
            escena = cv.resize(rgb, (ancho_d, alto_d), interpolation=cv.INTER_AREA)
            historial.append(desastres_model.predict(escena[None].astype('float32') / 255.,
                                                     verbose=0)[0])
            media = np.mean(historial, axis=0)
            i = int(np.argmax(media))
            texto_desastre = f'Desastre: {desastres[i]} {media[i]:.0%}'
        if texto_desastre:
            cv.putText(frame, texto_desastre, (10, 30), cv.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 165, 255), 2)

        cv.imshow('Proyecto 2 - tiempo real', frame)
        if cv.waitKey(1) == 27:  # ESC
            break
finally:
    cap.release()
    cv.destroyAllWindows()
