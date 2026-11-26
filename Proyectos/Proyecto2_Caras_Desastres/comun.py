"""Valores y preprocesamiento compartidos por el entrenamiento y el tiempo real.

El notebook de entrenamiento y tiempo_real.py importan este archivo para que
la CNN reciba exactamente la misma imagen al entrenar y al usarse en video.
"""
from pathlib import Path

import cv2 as cv
import numpy as np

BASE = Path(__file__).resolve().parent
DATASET_CARAS = BASE / '1_captura_caras' / 'dataset'
MODELOS = BASE / 'modelos'
MODELO_CARAS = MODELOS / 'caras.keras'
CLASES_CARAS = MODELOS / 'caras_clases.json'
MODELO_DESASTRES = MODELOS / 'desastres.keras'
CLASES_DESASTRES = MODELOS / 'desastres_clases.json'

# Haar: mismos parametros que haarcascade.py, con los que se creo el dataset.
HAAR_XML = 'haarcascade_frontalface_alt.xml'
HAAR_ESCALA = 1.3
HAAR_VECINOS = 5
LADO_MAXIMO = 720  # haarcascade.py reduce los cuadros grandes a 720 px

TAM_CARA = 64   # entrada de la CNN de caras: 64x64x3
RECORTE = 0.6   # se conserva el 60 % central del recorte de Haar: casi sin fondo
# Con 0.8 la red reconocia el fondo de cada video en lugar de la cara (ver notebook).


def cargar_haar():
    xml = BASE / '1_captura_caras' / HAAR_XML
    if not xml.is_file():
        xml = Path(cv.data.haarcascades) / HAAR_XML
    rostro = cv.CascadeClassifier(str(xml))
    if rostro.empty():
        raise RuntimeError(f'No se pudo cargar el clasificador: {xml}')
    return rostro


def reducir(frame):
    """Igual que haarcascade.py: reduce el cuadro a 720 px manteniendo proporciones."""
    alto, ancho = frame.shape[:2]
    escala = min(1.0, LADO_MAXIMO / max(alto, ancho))
    if escala < 1:
        frame = cv.resize(frame, (round(ancho * escala), round(alto * escala)),
                          interpolation=cv.INTER_AREA)
    return frame


def preparar_cara(cara_rgb):
    """Recorte de Haar en RGB (cualquier tamano) -> arreglo float32 64x64x3 en [0, 1]."""
    cara = cv.resize(cara_rgb, (200, 200))  # mismo tamano que guarda haarcascade.py
    margen = round(200 * (1 - RECORTE) / 2)
    cara = cara[margen:200 - margen, margen:200 - margen]
    cara = cv.resize(cara, (TAM_CARA, TAM_CARA), interpolation=cv.INTER_AREA)
    return cara.astype('float32') / 255.
