"""Caras en tiempo real, version mejorada: intenta no perder nunca la cara.

Usa el mismo modelo (modelos/caras.keras), el mismo Haar y el mismo recorte que
tiempo_real.py; solo agrega formas de encontrar la cara cuando el Haar normal falla:

1. Primero busca exactamente como tiempo_real.py. Solo si no encuentra nada prueba lo demas,
   asi en los casos normales el recorte (y el resultado) es el mismo.
2. Ecualiza la luz del cuadro (CLAHE) y busca con pasos mas finos (escala 1.1).
3. Si no encuentra, gira el cuadro +-15 y +-30 grados: caras con la cabeza inclinada.
   La cara se recorta del cuadro girado, o sea derecha, como en el entrenamiento.
4. Si no encuentra, prueba el Haar de perfil (izquierdo y derecho).
5. Si la cara recortada es mucho mas oscura o clara que las del entrenamiento, ajusta
   su brillo y contraste antes de pasarla a la CNN.
6. Si aun asi se pierde, mantiene el ultimo recuadro unos cuadros (seguimiento corto).
7. Promedia la prediccion de cada cara en los ultimos cuadros: el nombre no parpadea.

ESC para salir.
"""
import json
import sys
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from comun import (CLASES_CARAS, HAAR_ESCALA, HAAR_VECINOS, MODELO_CARAS, RECORTE,
                   cargar_haar, preparar_cara, reducir)

fuente = 0          # 0 = camara; para video: r'C:\Videos\prueba.mp4'
umbral = 0.70       # confianza minima para poner nombre
escala_busqueda = 1.1   # tiempo_real.py usa 1.3; mas chico = mas lento pero encuentra mas
angulos = (15, -15, 30, -30)   # giros que se prueban si no hay cara
cuadros_memoria = 10   # cuadros que se conserva una cara perdida
promedio = 5           # predicciones que se promedian por cara
tam_minimo = 40        # lado minimo de una cara, en pixeles del cuadro reducido
vecinos_fina, vecinos_girada, vecinos_perfil = 6, 7, 9   # evidencia que piden las busquedas extra
confirmar = 2          # cuadros seguidos que necesita una cara nueva antes de dibujarse
# Ajuste de luz (paso 5): DESACTIVADO desde el 2026-12-06. Se hizo cuando la red no tenia fotos
# con poca luz; ahora las tiene (sesiones nuevas y copias oscurecidas) y aclarar la cara la confunde:
# con fotos de Alberto no vistas, sin ajuste lo reconoce 90 % y con ajuste 68 %.
usar_ajuste_luz = False
# Brillo medio (0 a 1) de las caras del entrenamiento original: entre 0.39 y 0.61, promedio 0.52.
brillo_min, brillo_max, brillo_meta = 0.38, 0.63, 0.52

clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
frontal = cargar_haar()
perfil = cv.CascadeClassifier(str(Path(cv.data.haarcascades) / 'haarcascade_profileface.xml'))


def buscar(gray, clasificador, vecinos):
    # mas vecinos = el Haar pide mas evidencia: menos caras falsas
    return clasificador.detectMultiScale(gray, escala_busqueda, vecinos,
                                         minSize=(tam_minimo, tam_minimo))


def detectar(frame):
    """Devuelve [(recorte_rgb, esquinas 4x2 en el cuadro, como)] de cada cara encontrada."""
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    gray = clahe.apply(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))

    def cajas(rs, img_rgb, inv=None, espejo=False, como='frontal'):
        out = []
        for x, y, w, h in rs:
            esq = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            if espejo:   # el perfil derecho se busco en la imagen volteada
                esq[:, 0] = img_rgb.shape[1] - esq[:, 0]
                x = img_rgb.shape[1] - x - w
            recorte = img_rgb[y:y + h, x:x + w]
            if inv is not None:   # regresar las esquinas al cuadro sin girar
                esq = cv.transform(esq[None], inv)[0]
            out.append((recorte, esq, como))
        return out

    # 1. Igual que tiempo_real.py
    caras = cajas(frontal.detectMultiScale(cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
                                           HAAR_ESCALA, HAAR_VECINOS), rgb)
    if caras:
        return caras
    # 2. Frontal sobre el cuadro con la luz ecualizada y pasos mas finos
    caras = cajas(buscar(gray, frontal, vecinos_fina), rgb, como='fina')
    if caras:
        return caras
    # 3. Cabeza inclinada: se gira el cuadro y se busca de nuevo
    alto, ancho = gray.shape
    centro = (ancho / 2, alto / 2)
    for ang in angulos:
        M = cv.getRotationMatrix2D(centro, ang, 1.0)
        rs = buscar(cv.warpAffine(gray, M, (ancho, alto)), frontal, vecinos_girada)
        if len(rs):
            return cajas(rs, cv.warpAffine(rgb, M, (ancho, alto)), cv.invertAffineTransform(M),
                         como=f'girada {ang}')
    # 4. De perfil (el Haar de perfil solo ve un lado: se prueba tambien volteado)
    caras = cajas(buscar(gray, perfil, vecinos_perfil), rgb, como='perfil')
    volteada = cv.flip(gray, 1)
    caras += cajas(buscar(volteada, perfil, vecinos_perfil), rgb, espejo=True, como='perfil')
    return caras


def ajustar_luz(recorte_rgb):
    """Si la cara es mucho mas oscura o clara que las del entrenamiento, la acerca a ese brillo."""
    h, w = recorte_rgb.shape[:2]
    m = (1 - RECORTE) / 2   # mismo centro que mira preparar_cara
    centro = recorte_rgb[int(h * m):int(h * (1 - m)), int(w * m):int(w * (1 - m))]
    brillo = centro.mean() / 255.
    if brillo_min <= brillo <= brillo_max:
        return recorte_rgb   # luz normal: no se toca
    x = recorte_rgb.astype(np.float32) / 255.
    bajo, alto = np.percentile(centro, (1, 99)) / 255.
    x = np.clip((x - bajo) / max(alto - bajo, 1e-3), 0, 1)   # estirar el contraste
    gamma = np.log(brillo_meta) / np.log(max(min(x.mean(), 0.99), 0.01))
    return (np.clip(x ** gamma, 0, 1) * 255).astype(np.uint8)   # llevar el brillo a la meta


class Seguimiento:
    """Une las caras de un cuadro con las del anterior para promediar y no perderlas."""

    def __init__(self):
        self.caras = []   # dicts: centro, esquinas, probs (deque), perdida

    def actualizar(self, detectadas):
        usadas = set()
        for esq, prob in detectadas:
            c = esq.mean(0)
            lado = np.linalg.norm(esq[1] - esq[0])
            libres = [k for k in range(len(self.caras)) if k not in usadas]
            k = min(libres, key=lambda k: np.linalg.norm(self.caras[k]['centro'] - c), default=None)
            if k is not None and np.linalg.norm(self.caras[k]['centro'] - c) < lado * 0.6:
                cara = self.caras[k]
            else:
                cara = {'probs': deque(maxlen=promedio), 'vista': 0}
                self.caras.append(cara)
                k = len(self.caras) - 1
            usadas.add(k)
            cara.update(centro=c, esquinas=esq, perdida=0)
            cara['vista'] += 1
            cara['probs'].append(prob)
        for k, cara in enumerate(self.caras):
            if k not in usadas:
                cara['perdida'] += 1
        # una cara sin confirmar que se pierde se olvida enseguida (casi siempre era falsa)
        self.caras = [c for c in self.caras
                      if c['perdida'] <= (cuadros_memoria if c['vista'] >= confirmar else 0)]
        return [c for c in self.caras if c['vista'] >= confirmar]


def main():
    import keras
    if not MODELO_CARAS.is_file():
        raise SystemExit('Falta modelos/caras.keras: ejecuta antes 2_cnn_caras/CNN_caras.ipynb')
    caras_model = keras.models.load_model(MODELO_CARAS)
    personas = json.loads(CLASES_CARAS.read_text(encoding='utf-8'))
    seguimiento = Seguimiento()
    cap = cv.VideoCapture(fuente)
    try:
        if not cap.isOpened():
            raise RuntimeError('No se pudo abrir la camara o el video')
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = reducir(frame)
            encontradas = [(r, e) for r, e, _ in detectar(frame) if r.size]
            probs = []
            if encontradas:
                lote = np.array([preparar_cara(ajustar_luz(r) if usar_ajuste_luz else r)
                                 for r, _ in encontradas])
                probs = caras_model(lote, training=False).numpy()
            for cara in seguimiento.actualizar([(e, p) for (_, e), p in zip(encontradas, probs)]):
                media = np.mean(cara['probs'], axis=0)
                i = int(np.argmax(media))
                # la clase 'desconocido' (caras de otras personas) tambien se marca en rojo
                conocido = media[i] >= umbral and personas[i] != 'desconocido'
                color = (0, 255, 0) if conocido else (0, 0, 255)
                grosor = 2 if cara['perdida'] == 0 else 1   # linea delgada = cara recordada
                nombre = f'{personas[i]} {media[i]:.0%}' if conocido else 'desconocido'
                pts = cara['esquinas'].astype(np.int32)
                cv.polylines(frame, [pts], True, color, grosor)
                x, y = pts.min(0)
                cv.putText(frame, nombre, (int(x), int(max(y - 8, 15))),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv.imshow('Caras en tiempo real (mejorado)', frame)
            if cv.waitKey(1) == 27:  # ESC
                break
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()
