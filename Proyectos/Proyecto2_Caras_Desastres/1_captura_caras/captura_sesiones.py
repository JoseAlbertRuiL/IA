"""Captura caras en sesiones con distinta luz o fondo, sin tocar el dataset original.

Uso:  python captura_sesiones.py <persona> <sesion> [cantidad] [cada] [mejorado]
Ej.:  python captura_sesiones.py Alberto poca_luz 150 3
      python captura_sesiones.py Alberto de_lado 150 2 mejorado   (cabeza girada o de perfil)

Guarda en 1_captura_caras/nuevas/<persona>/<sesion>/cara_0001.jpg ... con el mismo
recorte que haarcascade.py (Haar 1.3/5 sobre el cuadro reducido a 720 px, 200x200).
Solo guarda cuando hay exactamente una cara. Cuenta regresiva antes de empezar; ESC sale.
"""
import sys
import time
from pathlib import Path

import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from comun import HAAR_ESCALA, HAAR_VECINOS, cargar_haar, reducir

persona = sys.argv[1]
sesion = sys.argv[2]
cantidad = int(sys.argv[3]) if len(sys.argv) > 3 else 150
cada = int(sys.argv[4]) if len(sys.argv) > 4 else 3   # 1 de cada N cuadros: fotos menos repetidas
# 'mejorado' (5o argumento): detecta como tiempo_real_mejorado.py (cabeza inclinada y de perfil)
mejorado = len(sys.argv) > 5 and sys.argv[5] == 'mejorado'
if mejorado:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '4_tiempo_real'))
    from tiempo_real_mejorado import detectar
    import numpy as np
fuente = 0
espera = 5   # segundos de cuenta regresiva

carpeta = Path(__file__).resolve().parent / 'nuevas' / persona / sesion
carpeta.mkdir(parents=True, exist_ok=True)
numero = max((int(p.stem.split('_')[-1]) for p in carpeta.glob('cara_*.jpg')), default=0)
guardadas = 0
rostro = cargar_haar()
cap = cv.VideoCapture(fuente)
try:
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir la camara')
    inicio = time.time()
    cuadro = 0
    while guardadas < cantidad:
        ret, frame = cap.read()
        if not ret:
            break
        frame = reducir(frame)
        vista = frame.copy()
        falta = espera - (time.time() - inicio)
        if falta > 0:
            texto = f'Empieza en {int(falta) + 1}...  ({persona} / {sesion})'
        else:
            cuadro += 1
            if mejorado:
                # recorte (RGB) tal como lo recibe la CNN en tiempo_real_mejorado.py
                caras = [(r, e, k) for r, e, k in detectar(frame) if r.size]
                if len(caras) == 1 and cuadro % cada == 0:
                    numero += 1
                    guardadas += 1
                    cv.imwrite(str(carpeta / f'cara_{numero:04d}.jpg'),
                               cv.resize(cv.cvtColor(caras[0][0], cv.COLOR_RGB2BGR), (200, 200)))
                for _, e, k in caras:
                    color = (0, 255, 0) if len(caras) == 1 else (0, 0, 255)
                    cv.polylines(vista, [e.astype(np.int32)], True, color, 2)
                    cv.putText(vista, k, tuple(int(v) for v in e[3]), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            else:
                rostros = rostro.detectMultiScale(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), HAAR_ESCALA, HAAR_VECINOS)
                if len(rostros) == 1 and cuadro % cada == 0:
                    x, y, w, h = rostros[0]
                    numero += 1
                    guardadas += 1
                    cv.imwrite(str(carpeta / f'cara_{numero:04d}.jpg'), cv.resize(frame[y:y+h, x:x+w], (200, 200)))
                for x, y, w, h in rostros:
                    cv.rectangle(vista, (x, y), (x + w, y + h), (0, 255, 0) if len(rostros) == 1 else (0, 0, 255), 2)
            texto = f'{persona} / {sesion}: {guardadas}/{cantidad}  - mueve un poco la cabeza'
        cv.putText(vista, texto, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv.putText(vista, texto, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv.imshow('Captura de caras', vista)
        if cv.waitKey(1) == 27:
            break
finally:
    cap.release()
    cv.destroyAllWindows()
    print(f'{guardadas} fotos nuevas en {carpeta} (total en la carpeta: {len(list(carpeta.glob("cara_*.jpg")))})')
