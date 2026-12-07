"""Caras en tiempo real (Haar + CNN). Los desastres van en desastres_tiempo_real.py.

Mismo bucle que 1_captura_caras/haarcascade.py, pero en lugar de guardar
recortes, cada cara se pasa a la CNN y se escribe el nombre sobre el video.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from comun import (CLASES_CARAS, HAAR_ESCALA, HAAR_VECINOS, MODELO_CARAS,
                   cargar_haar, preparar_cara, reducir)

import keras  # despues de comun para que el error de rutas salga primero

fuente = 0          # 0 = camara; para video: r'C:\Videos\prueba.mp4'
umbral = 0.70       # confianza minima

if not MODELO_CARAS.is_file():
    raise SystemExit('Falta modelos/caras.keras: ejecuta antes 2_cnn_caras/CNN_caras.ipynb')
caras_model = keras.models.load_model(MODELO_CARAS)
personas = json.loads(CLASES_CARAS.read_text(encoding='utf-8'))

rostro = cargar_haar()
cap = cv.VideoCapture(fuente)
try:
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir la camara o el video')
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = reducir(frame)
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)  # la CNN se entreno con RGB

        # --- Caras: Haar recorta, la CNN dice quien es ---
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        rostros = rostro.detectMultiScale(gray, HAAR_ESCALA, HAAR_VECINOS)
        if len(rostros) > 0:
            lote = np.array([preparar_cara(rgb[y:y+h, x:x+w]) for x, y, w, h in rostros])
            probs = caras_model.predict(lote, verbose=0)
            for (x, y, w, h), p in zip(rostros, probs):
                i = int(np.argmax(p))
                # la clase 'desconocido' (caras de otras personas) tambien se marca en rojo
                conocido = p[i] >= umbral and personas[i] != 'desconocido'
                nombre = f'{personas[i]} {p[i]:.0%}' if conocido else 'desconocido'
                color = (0, 255, 0) if conocido else (0, 0, 255)
                cv.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv.putText(frame, nombre, (x, max(y - 8, 15)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv.imshow('Caras en tiempo real', frame)
        if cv.waitKey(1) == 27:  # ESC
            break
finally:
    cap.release()
    cv.destroyAllWindows()
