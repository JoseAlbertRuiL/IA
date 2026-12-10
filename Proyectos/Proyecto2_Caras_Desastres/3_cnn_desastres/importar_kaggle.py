"""Agrega al dataset fotos del Disaster-Dataset de Kaggle (sarthaktandulje/disaster-damage-5class).

Lee las fotos directamente del zip (no hace falta extraer los 5 GB), quita las repetidas y las
que se parecen a un cuadro de los videos de prueba, recorta cada foto a 16:9 como los cuadros de
video y la guarda en dataset/<clase>/k<grupo>a_<numero>.jpg.

El prefijo k00-k09 reparte las fotos de cada clase en 10 grupos: el notebook y las pruebas los
tratan como "lugares" distintos. Volver a ejecutar el script borra y regenera solo las fotos k.
"""
import random
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np

ZIP = Path(r'C:\Users\jarlj\Downloads\archive.zip')
# Videos que NO se usan para entrenar: se quitan las fotos que se parezcan a alguno de sus cuadros
VIDEOS_PRUEBA = [Path(r'C:\Users\jarlj\OneDrive\Documents\Desktop\Videos_Desastres\Videonuevo.mp4')]
DATASET = Path(__file__).resolve().parent / 'dataset'
ANCHO, ALTO = 320, 180

# carpeta del zip -> (clase del proyecto, máximo de fotos)
CLASES = {
    'earthquake/earthquake/': ('terremoto', 1000),
    'disaster_dataset/disaster_dataset/fire/': ('incendio', 700),
    'disaster_dataset/disaster_dataset/landslide/': ('deslave', 310),
    'disaster_dataset/disaster_dataset/normal/': ('ninguno', 700),
}
GRUPOS = 10
PARECIDO_REPETIDA = 4      # bits distintos (de 64) para considerar dos fotos la misma
PARECIDO_A_PRUEBA = 6      # bits distintos para considerar una foto igual a un cuadro de prueba


def huella(img_bgr):
    """dHash de 64 bits: compara cada píxel con su vecino en una versión de 9x8 en grises."""
    g = cv.resize(cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY), (9, 8), interpolation=cv.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def distancia(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


def recortar_16_9(img):
    h, w = img.shape[:2]
    if w / h > 16 / 9:
        nuevo = round(h * 16 / 9); x = (w - nuevo) // 2; img = img[:, x:x + nuevo]
    else:
        nuevo = round(w * 9 / 16); y = (h - nuevo) // 2; img = img[y:y + nuevo]
    return cv.resize(img, (ANCHO, ALTO), interpolation=cv.INTER_AREA)


def huellas_de_prueba():
    hs = []
    for v in VIDEOS_PRUEBA:
        cap = cv.VideoCapture(str(v)); i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % 5 == 0:
                _, f = cap.retrieve(); hs.append(huella(f)); hs.append(huella(recortar_16_9(f)))
            i += 1
        cap.release()
    return np.array(hs)


def main():
    prueba = huellas_de_prueba()
    print('cuadros de prueba revisados:', len(prueba) // 2)
    z = zipfile.ZipFile(ZIP)
    for viejo in DATASET.glob('*/k[0-9][0-9]a_*.jpg'):   # se regeneran
        viejo.unlink()
    rng = random.Random(13)
    for pref, (clase, maximo) in CLASES.items():
        nombres = sorted(n for n in z.namelist() if n.startswith(pref) and n.lower().endswith('.jpg'))
        rng.shuffle(nombres)
        guardadas, vistas = 0, []
        quitadas = {'no se pudo leer': 0, 'repetida': 0, 'parecida a prueba': 0}
        destino = DATASET / clase
        destino.mkdir(parents=True, exist_ok=True)
        for n in nombres:
            if guardadas == maximo:
                break
            img = cv.imdecode(np.frombuffer(z.read(n), np.uint8), cv.IMREAD_COLOR)
            if img is None or min(img.shape[:2]) < 60:
                quitadas['no se pudo leer'] += 1; continue
            foto = recortar_16_9(img)
            h = huella(foto)
            if any(distancia(h, v) <= PARECIDO_REPETIDA for v in vistas):
                quitadas['repetida'] += 1; continue
            if len(prueba) and int(np.unpackbits(np.bitwise_xor(prueba, h), axis=1).sum(1).min()) <= PARECIDO_A_PRUEBA:
                quitadas['parecida a prueba'] += 1; continue
            vistas.append(h)
            grupo = guardadas % GRUPOS
            (destino / f'k{grupo:02d}a_{guardadas:05d}.jpg').write_bytes(cv.imencode('.jpg', foto)[1].tobytes())
            guardadas += 1
        print(f'{clase:10s} {guardadas} fotos agregadas de {len(nombres)} | quitadas: {quitadas}')


if __name__ == '__main__':
    main()
