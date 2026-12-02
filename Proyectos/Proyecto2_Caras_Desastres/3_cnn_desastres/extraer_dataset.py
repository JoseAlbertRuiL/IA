"""Saca de los videos los cuadros del dataset de desastres.

Cada fila de TOMAS es un tramo de un video sin cortes. La imagen se guarda en
dataset/<clase>/<lugar><toma>_<cuadro>.jpg (por ejemplo v02a_00003.jpg).

El "lugar" (v01, v02, ...) es lo que se usa para separar entrenamiento y prueba:
los cuadros del mismo lugar son casi iguales, asi que un lugar entero va a un
lado o al otro. Una compilacion tiene varios lugares.

Para agregar un video: una linea en VIDEOS y sus tramos en TOMAS.
"""
from pathlib import Path

import cv2 as cv

NUEVOS = Path(r'C:\Users\jarlj\OneDrive\Documents\Desktop\Videos_Desastres')
VIDEOS = {
    'base': Path(r'C:\Users\jarlj\Downloads\sin nombre.mp4'),
    'inc0': NUEVOS / 'Incendio' / '20261129-1821-15.8183495.mp4',
    'inc1': NUEVOS / 'Incendio' / '20261129-1834-20.8245542.mp4',
    'tsu': NUEVOS / 'Tsunami' / '20261129-1838-08.6095401.mp4',
    'tor': NUEVOS / 'Tornado' / '20261129-1845-57.9468665.mp4',
    'des': NUEVOS / 'Deslave' / '20261129-1852-29.3830910.mp4',
    'ter': NUEVOS / 'Terremoto' / '20261202-1454-50.1022767.mp4',
    'tsu2': NUEVOS / 'Tsunami' / '20261202-1505-50.0135797.mp4',
}
# NO usar para entrenar: Videos_Desastres\Videonuevo.mp4 es el video de prueba.
MAX_POR_LUGAR = 150   # imagenes por lugar: evita que un video largo domine su clase
PASO_BASE = 3         # del video 'base' (el que se va a reproducir) se saca 1 de cada 3 cuadros
margen = 3            # cuadros que se ignoran junto a cada corte
ANCHO, ALTO = 320, 180
DATASET = Path(__file__).resolve().parent / 'dataset'

# video, clase, lugar, toma, primer cuadro, ultimo cuadro, (x1, y1, x2, y2) zona util en fraccion.
# La zona util quita barras negras, logos, subtitulos, controles de YouTube y la barra de
# tareas: si no, la red puede aprender esas cosas en lugar del desastre.
P = (0.00, 0.10, 1.00, 0.86)   # grabacion de pantalla a todo lo ancho
B = (0.14, 0.10, 0.86, 0.86)   # video 4:3 con barras negras a los lados
T = (0.00, 0.06, 1.00, 0.88)   # grabacion limpia: solo quita fechas y marcas de agua
TOMAS = [
    # --- video original ---
    ('base', 'incendio',  'v01', 'a',    0,  439, (0.00, 0.14, 1.00, 1.00)),
    ('base', 'incendio',  'v01', 'b',  440,  515, (0.00, 0.14, 0.97, 1.00)),
    ('base', 'tsunami',   'v01', 'a',  516,  582, (0.12, 0.10, 0.88, 1.00)),
    ('base', 'tsunami',   'v01', 'b',  583,  995, (0.00, 0.10, 1.00, 1.00)),
    ('base', 'tsunami',   'v01', 'c',  996, 1171, (0.12, 0.10, 0.88, 1.00)),
    ('base', 'tsunami',   'v01', 'd', 1172, 1316, (0.12, 0.18, 0.88, 0.74)),
    ('base', 'tsunami',   'v01', 'e', 1317, 1407, (0.12, 0.18, 0.88, 0.74)),
    ('base', 'tsunami',   'v01', 'f', 1408, 1502, (0.12, 0.18, 0.88, 0.74)),
    ('base', 'tornado',   'v01', 'a', 1503, 2411, (0.00, 0.00, 0.67, 1.00)),
    ('base', 'deslave',   'v01', 'a', 2412, 2982, (0.00, 0.17, 1.00, 0.77)),
    ('base', 'deslave',   'v01', 'b', 2983, 3309, (0.35, 0.00, 0.65, 0.84)),
    ('base', 'terremoto', 'v01', 'a', 3310, 4203, (0.00, 0.00, 1.00, 0.77)),
    ('base', 'terremoto', 'v01', 'b', 4204, 4468, (0.00, 0.00, 1.00, 0.77)),
    ('base', 'terremoto', 'v01', 'c', 4469, 4563, (0.00, 0.00, 1.00, 0.77)),
    # --- incendio ---
    ('inc0', 'incendio', 'v02', 'a',    0,  310, P),
    ('inc1', 'incendio', 'v03', 'a',  100,  330, P),
    ('inc1', 'incendio', 'v03', 'b',  467,  560, P),
    ('inc1', 'incendio', 'v03', 'c',  587,  856, P),
    ('inc1', 'incendio', 'v03', 'd',  857, 1628, P),
    ('inc1', 'incendio', 'v04', 'a', 1980, 2426, (0.32, 0.12, 0.68, 0.88)),
    ('inc1', 'incendio', 'v05', 'a', 2427, 2522, (0.14, 0.12, 0.86, 0.70)),
    ('inc1', 'incendio', 'v05', 'b', 2540, 2780, (0.14, 0.12, 0.86, 0.70)),
    ('inc1', 'incendio', 'v05', 'c', 2870, 2990, (0.14, 0.12, 0.86, 0.70)),
    # --- tsunami ---
    ('tsu', 'tsunami', 'v02', 'a',  440,  560, (0.00, 0.32, 0.66, 0.86)),
    ('tsu', 'tsunami', 'v02', 'b',  657,  696, (0.00, 0.32, 0.66, 0.86)),
    ('tsu', 'tsunami', 'v02', 'c',  697,  930, (0.00, 0.32, 0.66, 0.86)),
    ('tsu', 'tsunami', 'v03', 'a', 1043, 1693, (0.00, 0.20, 0.88, 0.86)),
    ('tsu', 'tsunami', 'v03', 'b', 1694, 2173, (0.00, 0.20, 0.88, 0.86)),
    ('tsu', 'tsunami', 'v04', 'a', 2174, 2405, P),
    ('tsu', 'tsunami', 'v04', 'b', 2406, 2585, P),
    ('tsu', 'tsunami', 'v04', 'c', 2604, 2675, P),
    ('tsu', 'tsunami', 'v04', 'd', 2676, 3800, P),
    ('tsu', 'tsunami', 'v04', 'e', 3887, 4192, P),
    ('tsu', 'tsunami', 'v05', 'a', 4195, 5150, (0.04, 0.10, 0.93, 0.88)),
    ('tsu', 'tsunami', 'v05', 'b', 5600, 6010, (0.04, 0.10, 0.93, 0.88)),
    # --- tornado ---
    ('tor', 'tornado', 'v02', 'a',    0, 1000, P),
    ('tor', 'tornado', 'v03', 'a', 1310, 1385, P),
    ('tor', 'tornado', 'v03', 'b', 1386, 1760, P),
    ('tor', 'tornado', 'v04', 'a', 2018, 2700, P),
    ('tor', 'tornado', 'v05', 'a', 3777, 3855, (0.00, 0.10, 1.00, 0.84)),
    ('tor', 'tornado', 'v06', 'a', 3917, 4352, (0.00, 0.10, 1.00, 0.84)),
    ('tor', 'tornado', 'v06', 'b', 4353, 4437, (0.00, 0.10, 1.00, 0.64)),
    ('tor', 'tornado', 'v07', 'a', 4656, 4787, (0.00, 0.10, 1.00, 0.62)),
    ('tor', 'tornado', 'v08', 'a', 4788, 4923, (0.00, 0.10, 1.00, 0.64)),
    ('tor', 'tornado', 'v09', 'a', 4924, 5172, (0.00, 0.12, 1.00, 0.68)),
    ('tor', 'tornado', 'v10', 'a', 5173, 5511, (0.00, 0.10, 1.00, 0.84)),
    ('tor', 'tornado', 'v11', 'a', 5512, 5887, (0.00, 0.12, 1.00, 0.84)),
    # --- deslave ---
    ('des', 'deslave', 'v02', 'a',   60,  195, B),
    ('des', 'deslave', 'v03', 'a',  240,  468, B),
    ('des', 'deslave', 'v04', 'a',  570,  633, P),
    ('des', 'deslave', 'v06', 'a', 1010, 1054, P),
    ('des', 'deslave', 'v06', 'b', 1055, 1141, P),
    ('des', 'deslave', 'v07', 'a', 1142, 1436, P),
    ('des', 'deslave', 'v08', 'a', 1750, 2180, B),
    ('des', 'deslave', 'v09', 'a', 2880, 3252, P),
    ('des', 'deslave', 'v10', 'a', 3500, 4005, B),
    ('des', 'deslave', 'v11', 'a', 4006, 4079, B),
    ('des', 'deslave', 'v12', 'a', 4080, 4120, B),
    ('des', 'deslave', 'v13', 'a', 4170, 4528, (0.00, 0.10, 0.72, 0.86)),
    ('des', 'deslave', 'v14', 'a', 4529, 5097, (0.14, 0.10, 0.86, 0.66)),
    # --- ninguno: escenas sin desastre (por ahora, lo de antes de un deslave) ---
    # Provisional: son pocas y casi todas carreteras con lluvia. Faltan escenas
    # normales variadas (calles, ciudades, playas tranquilas, bosques, interiores).
    ('des', 'ninguno', 'v02', 'a',    0,   58, B),
    ('des', 'ninguno', 'v03', 'a',  469,  550, P),
    ('des', 'ninguno', 'v04', 'a',  874,  960, P),
    ('des', 'ninguno', 'v05', 'a', 1500, 1600, B),
    # --- terremoto (camaras de seguridad): solo el final de cada toma, cuando ya tiembla ---
    ('ter', 'terremoto', 'v02', 'a',   70,  216, T),
    ('ter', 'terremoto', 'v03', 'a',  290,  428, T),
    ('ter', 'terremoto', 'v04', 'a',  600, 1284, T),
    ('ter', 'terremoto', 'v05', 'a', 1360, 1442, T),
    ('ter', 'terremoto', 'v05', 'b', 1930, 1950, T),
    ('ter', 'terremoto', 'v06', 'a', 1530, 1702, (0.12, 0.06, 0.88, 0.88)),
    ('ter', 'terremoto', 'v07', 'a', 1790, 1924, T),
    ('ter', 'terremoto', 'v08', 'a', 2140, 2524, T),
    ('ter', 'terremoto', 'v09', 'a', 2700, 3018, T),
    # --- tsunami (segundo video) ---
    ('tsu2', 'tsunami', 'v06', 'a',   72,  356, T),
    ('tsu2', 'tsunami', 'v06', 'b',  360,  645, T),
    ('tsu2', 'tsunami', 'v07', 'a',  700, 1558, T),
    ('tsu2', 'tsunami', 'v08', 'a', 1565, 2325, T),
    ('tsu2', 'tsunami', 'v09', 'a', 2330, 2389, T),
    ('tsu2', 'tsunami', 'v10', 'a', 2420, 2759, T),
    ('tsu2', 'tsunami', 'v11', 'a', 2842, 2890, T),
    ('tsu2', 'tsunami', 'v12', 'a', 2896, 3905, T),
]

# El video 'base' tambien se guarda completo (lugar v00), con sus letreros y
# recuadros, porque asi lo recibe desastres_tiempo_real.py.
TOMAS += [(v, clase, 'v00', toma, ini, fin, (0, 0, 1, 1))
          for v, clase, lugar, toma, ini, fin, _ in TOMAS if v == 'base']


def pasos():
    """Cada cuantos cuadros guardar en cada lugar para no pasar de MAX_POR_LUGAR."""
    total = {}
    for _, clase, lugar, _, ini, fin, _ in TOMAS:
        total[clase, lugar] = total.get((clase, lugar), 0) + fin - ini - 2 * margen
    return {k: PASO_BASE if k[1] in ('v00', 'v01') else max(3, -(-n // MAX_POR_LUGAR))
            for k, n in total.items()}


def extraer(nombre, ruta, paso, cuenta):
    tomas = [t[1:] for t in TOMAS if t[0] == nombre]
    cap = cv.VideoCapture(str(ruta))
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for clase, lugar, toma, ini, fin, (x1, y1, x2, y2) in tomas:
            if ini + margen <= i <= fin - margen and (i - ini) % paso[clase, lugar] == 0:
                h, w = frame.shape[:2]
                zona = frame[round(y1*h):round(y2*h), round(x1*w):round(x2*w)]
                zona = cv.resize(zona, (ANCHO, ALTO), interpolation=cv.INTER_AREA)
                destino = DATASET / clase
                destino.mkdir(parents=True, exist_ok=True)
                # write_bytes admite acentos en la ruta; cv.imwrite no en Windows
                (destino / f'{lugar}{toma}_{i:05d}.jpg').write_bytes(
                    cv.imencode('.jpg', zona)[1].tobytes())
                cuenta[clase, lugar] = cuenta.get((clase, lugar), 0) + 1
        i += 1
    cap.release()


def main():
    faltan = [str(r) for r in VIDEOS.values() if not r.is_file()]
    if faltan:   # se revisa antes de borrar nada
        raise SystemExit('No se encontraron estos videos:\n' + '\n'.join(faltan))
    paso, cuenta = pasos(), {}
    for viejo in DATASET.glob('*/v[0-9][0-9][a-z]_*.jpg'):   # se regenera desde los videos
        viejo.unlink()
    for nombre, ruta in VIDEOS.items():
        extraer(nombre, ruta, paso, cuenta)
    for clase in sorted({c for c, _ in cuenta}):
        print(f'{clase:10s}', sum(n for (c, _), n in cuenta.items() if c == clase), 'imagenes |',
              ' '.join(f'{l}:{n}' for (c, l), n in sorted(cuenta.items()) if c == clase))
    print('Total:', sum(cuenta.values()))


if __name__ == '__main__':
    main()
