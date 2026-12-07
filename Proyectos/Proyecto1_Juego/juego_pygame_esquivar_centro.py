#!/usr/bin/env python3
"""
Cascarón: esquivar con movimiento en 8 direcciones + registro de datos.

Modos de entrenamiento (para compararlos):
  - Árbol de decisión            -> entrenar_arbol()
  - Red neuronal multicapa (MLP) -> entrenar_mlp()
Los dos aprenden de los datos del modo Manual y juegan con decision_auto().
"""

from __future__ import annotations

import csv
import math
import os
import random
import threading
import time
import warnings
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import joblib  # guarda y carga los modelos entrenados (viene con scikit-learn)
import numpy as np
import pygame
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier  # red neuronal multicapa
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier  # árbol de decisión

BASE_W, BASE_H = 1280, 800
WINDOW_FRACTION = 0.90
N_PELOTAS = 2
CSV_NAME = "datos_esquivar.csv"

ACCION_QUIETO = 0
ACCION_ARR = 1
ACCION_ABA = 2
ACCION_IZQ = 3
ACCION_DER = 4
ACCION_ARR_IZQ = 5
ACCION_ARR_DER = 6
ACCION_ABA_IZQ = 7
ACCION_ABA_DER = 8

ACCION_NOMBRES = {
    ACCION_QUIETO: "quieto",
    ACCION_ARR: "arriba",
    ACCION_ABA: "abajo",
    ACCION_IZQ: "izq",
    ACCION_DER: "der",
    ACCION_ARR_IZQ: "arr-izq",
    ACCION_ARR_DER: "arr-der",
    ACCION_ABA_IZQ: "aba-izq",
    ACCION_ABA_DER: "aba-der",
}


def dirs_a_accion(dx: int, dy: int) -> int:
    return {
        (0, 0): ACCION_QUIETO,
        (0, -1): ACCION_ARR,
        (0, 1): ACCION_ABA,
        (-1, 0): ACCION_IZQ,
        (1, 0): ACCION_DER,
        (-1, -1): ACCION_ARR_IZQ,
        (1, -1): ACCION_ARR_DER,
        (-1, 1): ACCION_ABA_IZQ,
        (1, 1): ACCION_ABA_DER,
    }.get((dx, dy), ACCION_QUIETO)


def accion_a_dirs(accion: int) -> Tuple[int, int]:
    return {
        ACCION_QUIETO: (0, 0),
        ACCION_ARR: (0, -1),
        ACCION_ABA: (0, 1),
        ACCION_IZQ: (-1, 0),
        ACCION_DER: (1, 0),
        ACCION_ARR_IZQ: (-1, -1),
        ACCION_ARR_DER: (1, -1),
        ACCION_ABA_IZQ: (-1, 1),
        ACCION_ABA_DER: (1, 1),
    }.get(accion, (0, 0))


def tamano_ventana() -> Tuple[int, int]:
    pygame.display.init()
    info = pygame.display.Info()
    sw = info.current_w or BASE_W
    sh = info.current_h or BASE_H
    w = min(max(BASE_W, int(sw * WINDOW_FRACTION)), max(640, sw - 40))
    h = min(max(BASE_H, int(sh * WINDOW_FRACTION)), max(480, sh - 80))
    return w, h


@dataclass
class Sample:
    ball1_dx: float
    ball1_dy: float
    ball1_vx: float
    ball1_vy: float
    ball2_dx: float
    ball2_dy: float
    ball2_vx: float
    ball2_vy: float
    chase_dx: float
    chase_dy: float
    player_x: float
    player_y: float
    move_dx: int
    move_dy: int
    accion: int


FEATURE_NAMES = [
    "ball1_dx",
    "ball1_dy",
    "ball1_vx",
    "ball1_vy",
    "ball2_dx",
    "ball2_dy",
    "ball2_vx",
    "ball2_vy",
    "chase_dx",
    "chase_dy",
    "player_x",
    "player_y",
    "move_dx",
    "move_dy",
    "accion",
]

# Entradas (X) de los dos modelos: lo que el jugador "ve" en cada frame.
# move_dx, move_dy y accion no entran: accion es la salida (y) que aprenden.
ENTRADAS_MODELO = FEATURE_NAMES[:12]
MIN_MUESTRAS = 50  # frames mínimos de juego manual para poder entrenar

MODELO_ARBOL = "arbol"
MODELO_MLP = "mlp"
NOMBRE_MODELO = {
    MODELO_ARBOL: "Árbol de decisión",
    MODELO_MLP: "Red neuronal MLP",
}
# Los modelos entrenados se guardan aquí y se cargan solos al abrir el juego.
CARPETA_MODELOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos")
ARCHIVO_MODELO = {MODELO_ARBOL: "arbol.joblib", MODELO_MLP: "mlp.joblib"}


# Tamaño actual de la pantalla (Juego lo actualiza al abrir y al cambiar a pantalla completa).
# calcular_caracteristicas lo lee al predecir: así la distancia a las paredes sigue siendo
# correcta aunque se cambie el tamaño de la pantalla después de entrenar.
PANTALLA: Dict[str, int] = {"ancho": BASE_W, "alto": BASE_H}


# ---- preparación de datos (la usan los dos modelos) ----
# Orden de las columnas de ENTRADAS_MODELO:
#   0-3 pelota 1 (dx, dy, vx, vy) | 4-7 pelota 2 | 8-9 perseguidor (dx, dy) | 10-11 jugador (x, y)
def calcular_caracteristicas(X, pantalla: Dict[str, int] = PANTALLA) -> np.ndarray:
    """Agrega a las 12 entradas lo que una persona mira al esquivar:
    qué tan cerca está cada peligro, hacia dónde está y si se acerca."""
    ancho, alto = pantalla["ancho"], pantalla["alto"]  # tamaño actual de la pantalla
    X = np.asarray(X, dtype=float)
    columnas = [X]
    for b in (0, 4):  # pelota 1 y pelota 2
        dx, dy, vx, vy = X[:, b], X[:, b + 1], X[:, b + 2], X[:, b + 3]
        dist = np.hypot(dx, dy) + 1e-6
        acercamiento = -(dx * vx + dy * vy) / dist  # > 0 si la pelota viene hacia el jugador
        columnas += [dist, dx / dist, dy / dist, acercamiento]
    cx, cy = X[:, 8], X[:, 9]
    dist_c = np.hypot(cx, cy) + 1e-6
    columnas += [dist_c, cx / dist_c, cy / dist_c]
    columnas += [ancho - X[:, 10], alto - X[:, 11]]  # distancia a la pared derecha y a la de abajo
    return np.column_stack(columnas)


def reflejar_datos(X: np.ndarray, y: np.ndarray, ancho: int, alto: int):
    """Multiplica los datos x4 reflejando la pantalla (horizontal, vertical y ambos).
    Esquivar por la izquierda es lo mismo que esquivar por la derecha en espejo,
    así los modelos aprenden las dos situaciones aunque el jugador solo viviera una."""
    Xs, ys = [X], [y]
    for sx, sy in ((-1, 1), (1, -1), (-1, -1)):
        Xm = X.copy()
        for b in (0, 4):  # pelotas: posición y velocidad
            Xm[:, b] *= sx
            Xm[:, b + 2] *= sx
            Xm[:, b + 1] *= sy
            Xm[:, b + 3] *= sy
        Xm[:, 8] *= sx  # perseguidor
        Xm[:, 9] *= sy
        if sx < 0:
            Xm[:, 10] = ancho - Xm[:, 10]  # jugador
        if sy < 0:
            Xm[:, 11] = alto - Xm[:, 11]
        # la acción también se refleja: "izq" pasa a "der", "arriba" a "abajo"...
        ym = np.array(
            [dirs_a_accion(accion_a_dirs(a)[0] * sx, accion_a_dirs(a)[1] * sy) for a in y]
        )
        Xs.append(Xm)
        ys.append(ym)
    return np.vstack(Xs), np.concatenate(ys)


@dataclass
class Pelota:
    rect: pygame.Rect
    vx: float
    vy: float


@dataclass
class Perseguidor:
    x: float
    y: float
    radio: float
    velocidad: float

    def hitbox(self) -> pygame.Rect:
        r = int(self.radio)
        return pygame.Rect(int(self.x) - r, int(self.y) - r, r * 2, r * 2)


class Juego:
    def __init__(self) -> None:
        pygame.init()
        self.w, self.h = tamano_ventana()
        PANTALLA.update(ancho=self.w, alto=self.h)
        self._ventana = (self.w, self.h)
        self.pantalla = pygame.display.set_mode(self._ventana)
        pygame.display.set_caption("Esquivar pelotas")
        self._fullscreen = False

        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)

        self.scale = max(1.0, min(self.w / BASE_W, self.h / BASE_H) * 1.15)
        self.speed = max(3, int(6 * self.scale))
        self.player_size = (int(36 * self.scale), int(52 * self.scale))
        self.ball_size = (int(22 * self.scale), int(22 * self.scale))

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))
        self._cargar_assets()

        self.corriendo = True
        self.modo_auto = False
        self.datos: List[Sample] = []
        self.colisiones = 0
        self.frames_vivos = 0
        self.frame_i = 0
        self.frame_tick = 0

        # Modelos de los dos modos de entrenamiento (árbol de decisión y MLP).
        # self.modelo es el que usa el modo Auto en este momento.
        self.modelo = None
        self.modelo_activo: Optional[str] = None
        self._limpiar_modelos()
        self.msg_inicio = self._cargar_modelos()  # modelos de entrenamientos anteriores

        self.jugador = pygame.Rect(0, 0, *self.player_size)
        self.pelotas: List[Pelota] = []
        self.perseguidor: Optional[Perseguidor] = None
        self._reset()

    def _cargar_assets(self) -> None:
        def load(path: str, size: Tuple[int, int], color=(180, 180, 180)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except Exception:
                s = pygame.Surface(size, pygame.SRCALPHA)
                s.fill((*color, 255))
                return s

        base = os.path.dirname(os.path.abspath(__file__))
        sp = os.path.join(base, "assets", "sprites")
        gm = os.path.join(base, "assets", "game")
        self.frames = [
            load(os.path.join(sp, f"mono_frame_{i}.png"), self.player_size) for i in (1, 2, 3, 4)
        ]
        self.ball_img = load(os.path.join(sp, "purple_ball.png"), self.ball_size, (160, 100, 255))
        self.ball_img2 = self.ball_img.copy()
        self.ball_img2.fill((255, 120, 40, 80), special_flags=pygame.BLEND_RGBA_ADD)
        self.fondo = load(os.path.join(gm, "fondo2.png"), (self.w, self.h), (30, 35, 50))

    def _reset(self) -> None:
        self.jugador.center = (self.w // 2, self.h // 2)
        self.frames_vivos = 0
        self.pelotas.clear()
        for i in range(N_PELOTAS):
            side = -1 if i % 2 == 0 else 1
            x = int(self.w * 0.1) if side < 0 else int(self.w * 0.9)
            y = random.randint(40, self.h - 40)
            vx = random.uniform(3.5, 7.5) * self.scale * side
            vy = random.uniform(-5.0, 5.0) * self.scale
            if abs(vy) < 1.5 * self.scale:
                vy = 2.5 * self.scale * (1 if i % 2 == 0 else -1)
            self.pelotas.append(Pelota(pygame.Rect(x, y, *self.ball_size), vx, vy))

        ang = random.uniform(0, math.tau)
        dist = min(self.w, self.h) * 0.35
        self.perseguidor = Perseguidor(
            x=self.w / 2 + math.cos(ang) * dist,
            y=self.h / 2 + math.sin(ang) * dist,
            radio=28 * self.scale,
            velocidad=2.8 * self.scale,
        )

    # ---- movimiento ----
    def _dir_teclado(self, keys) -> Tuple[int, int]:
        dx = dy = 0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            dx -= 1
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            dx += 1
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            dy -= 1
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            dy += 1
        return max(-1, min(1, dx)), max(-1, min(1, dy))

    def _mover_jugador(self, dx: int, dy: int) -> None:
        self.jugador.x += dx * self.speed
        self.jugador.y += dy * self.speed
        self.jugador.clamp_ip(self.pantalla.get_rect())

    def _mover_pelotas(self) -> None:
        for p in self.pelotas:
            p.rect.x += int(p.vx)
            p.rect.y += int(p.vy)
            if p.rect.left <= 0 or p.rect.right >= self.w:
                p.vx *= -1
                p.rect.x = max(0, min(p.rect.x, self.w - p.rect.w))
            if p.rect.top <= 0 or p.rect.bottom >= self.h:
                p.vy *= -1
                p.rect.y = max(0, min(p.rect.y, self.h - p.rect.h))

    def _mover_perseguidor(self) -> None:
        assert self.perseguidor is not None
        dx = self.jugador.centerx - self.perseguidor.x
        dy = self.jugador.centery - self.perseguidor.y
        dist = math.hypot(dx, dy) or 1.0
        self.perseguidor.x += self.perseguidor.velocidad * dx / dist
        self.perseguidor.y += self.perseguidor.velocidad * dy / dist
        r = self.perseguidor.radio
        self.perseguidor.x = max(r, min(self.w - r, self.perseguidor.x))
        self.perseguidor.y = max(r, min(self.h - r, self.perseguidor.y))

    def _colision(self) -> bool:
        assert self.perseguidor is not None
        if self.jugador.colliderect(self.perseguidor.hitbox()):
            return True
        return any(self.jugador.colliderect(p.rect) for p in self.pelotas)

    # ---- datos ----
    def _feat_pelota(self, p: Pelota) -> Tuple[float, float, float, float]:
        return (
            float(p.rect.centerx - self.jugador.centerx),
            float(p.rect.centery - self.jugador.centery),
            float(p.vx),
            float(p.vy),
        )

    def construir_sample(self, move_dx: int, move_dy: int) -> Sample:
        assert self.perseguidor is not None
        f: List[float] = []
        for i in range(2):
            if i < len(self.pelotas):
                f.extend(self._feat_pelota(self.pelotas[i]))
            else:
                f.extend([0.0, 0.0, 0.0, 0.0])
        return Sample(
            ball1_dx=f[0],
            ball1_dy=f[1],
            ball1_vx=f[2],
            ball1_vy=f[3],
            ball2_dx=f[4],
            ball2_dy=f[5],
            ball2_vx=f[6],
            ball2_vy=f[7],
            chase_dx=float(self.perseguidor.x - self.jugador.centerx),
            chase_dy=float(self.perseguidor.y - self.jugador.centery),
            player_x=float(self.jugador.centerx),
            player_y=float(self.jugador.centery),
            move_dx=int(move_dx),
            move_dy=int(move_dy),
            accion=dirs_a_accion(move_dx, move_dy),
        )

    def registrar(self, move_dx: int, move_dy: int) -> None:
        self.datos.append(self.construir_sample(move_dx, move_dy))

    def exportar_csv(self) -> str:
        if not self.datos:
            return "No hay datos."
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_NAME)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FEATURE_NAMES)
            w.writeheader()
            for s in self.datos:
                w.writerow(asdict(s))
        return f"Guardado {CSV_NAME} ({len(self.datos)} filas)."

    # ---- entrenamiento (común a los dos modelos) ----
    def _limpiar_modelos(self) -> None:
        self.modelos: Dict[str, object] = {MODELO_ARBOL: None, MODELO_MLP: None}
        # (precisión con datos de entrenamiento, precisión con datos de prueba)
        self.precision: Dict[str, Optional[Tuple[float, float]]] = {
            MODELO_ARBOL: None,
            MODELO_MLP: None,
        }
        # Desempeño jugando en Auto, para comparar los dos modelos
        self.stats = {m: {"frames": 0, "golpes": 0} for m in (MODELO_ARBOL, MODELO_MLP)}

    def _datos_entrenamiento(self) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
        """X, y y su origen. Usa los datos en memoria; si no hay, lee el CSV exportado."""
        filas = [asdict(s) for s in self.datos]
        origen = "memoria"
        if not filas:
            ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_NAME)
            if os.path.exists(ruta):
                with open(ruta, newline="", encoding="utf-8") as f:
                    filas = list(csv.DictReader(f))
                origen = CSV_NAME
        if len(filas) < MIN_MUESTRAS:
            return None
        X = np.array([[float(r[c]) for c in ENTRADAS_MODELO] for r in filas])
        y = np.array([int(r["accion"]) for r in filas])
        return X, y, origen

    def _caracteristicas(self) -> FunctionTransformer:
        """Paso de los modelos que calcula las variables extra (calcular_caracteristicas).
        No recibe el tamaño de la pantalla: lo lee de PANTALLA en cada predicción."""
        return FunctionTransformer(calcular_caracteristicas)

    def _entrenar(self, tipo: str, modelo) -> str:
        """Entrena con el primer 80 % de los frames y mide con el último 20 %."""
        datos = self._datos_entrenamiento()
        if datos is None:
            return f"Faltan datos: juega en Manual (M) al menos {MIN_MUESTRAS} frames."
        X, y, origen = datos
        if len(np.unique(y)) < 2:
            return "Los datos solo tienen una acción: muévete más en Manual."

        # Prueba = los últimos frames jugados, no frames al azar: dos frames
        # seguidos son casi iguales y, si uno queda en entrenamiento y otro en
        # prueba, el modelo "acierta" sin haber aprendido a jugar.
        corte = int(len(X) * 0.8)
        X_tr, X_te, y_tr, y_te = X[:corte], X[corte:], y[:corte], y[corte:]

        X_aum, y_aum = reflejar_datos(X_tr, y_tr, self.w, self.h)
        parametros_fit = {}
        if isinstance(modelo, GridSearchCV):
            # Bloques de tiempo para la validación cruzada: cada frame y sus
            # 3 reflejos quedan en el mismo bloque (mismo motivo que arriba).
            bloque = np.arange(len(X_tr)) * 3 // len(X_tr)
            parametros_fit["groups"] = np.tile(bloque, 4)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            modelo.fit(X_aum, y_aum, **parametros_fit)

        acc_tr = accuracy_score(y_tr, modelo.predict(X_tr))
        acc_te = accuracy_score(y_te, modelo.predict(X_te)) if len(X_te) else 0.0
        self.modelos[tipo] = modelo
        self.precision[tipo] = (acc_tr, acc_te)
        self.stats[tipo] = {"frames": 0, "golpes": 0}
        guardado = self._guardar_modelo(
            tipo, modelo, {"precision": (acc_tr, acc_te), "frames": len(X), "fecha": time.strftime("%d/%m %H:%M")}
        )
        msg = (
            f"{NOMBRE_MODELO[tipo]} listo con {len(X)} frames ({origen}): "
            f"prueba {acc_te:.0%}, entrenamiento {acc_tr:.0%} | {guardado}"
        )
        if isinstance(modelo, GridSearchCV):
            p = modelo.best_params_
            msg += (
                f" | mejor: profundidad {p['decisiontreeclassifier__max_depth']}, "
                f"hoja {p['decisiontreeclassifier__min_samples_leaf']}, "
                f"{p['decisiontreeclassifier__criterion']}"
            )
        return msg

    # ---- guardar y cargar los modelos entrenados ----
    def _guardar_modelo(self, tipo: str, modelo, info: Dict[str, object]) -> str:
        """Guarda el modelo en modelos/ para que el juego lo cargue la próxima vez."""
        if isinstance(modelo, GridSearchCV):
            modelo = modelo.best_estimator_  # solo el mejor árbol, no las 40 pruebas
        try:
            os.makedirs(CARPETA_MODELOS, exist_ok=True)
            joblib.dump({"modelo": modelo, **info}, os.path.join(CARPETA_MODELOS, ARCHIVO_MODELO[tipo]))
            return f"guardado en modelos/{ARCHIVO_MODELO[tipo]}"
        except Exception as error:  # sin guardar, el modelo igual sirve en esta partida
            return f"no se pudo guardar: {error}"

    def _cargar_modelos(self) -> str:
        """Carga los modelos guardados en entrenamientos anteriores, si existen."""
        cargados, errores = [], []
        for tipo, archivo in ARCHIVO_MODELO.items():
            ruta = os.path.join(CARPETA_MODELOS, archivo)
            if not os.path.exists(ruta):
                continue
            try:
                guardado = joblib.load(ruta)
                self.modelos[tipo] = guardado["modelo"]
                self.precision[tipo] = guardado["precision"]
                cargados.append(f"{NOMBRE_MODELO[tipo]} ({guardado['frames']} frames, {guardado['fecha']})")
            except Exception as error:
                errores.append(f"{NOMBRE_MODELO[tipo]}: {error}")
        partes = []
        if cargados:
            partes.append("Modelos cargados: " + ", ".join(cargados))
        if errores:
            partes.append("No se pudo cargar: " + "; ".join(errores))
        return " | ".join(partes)

    def _entrenar_sin_congelar(self, entrenar, texto: str) -> str:
        """Entrena en un hilo aparte y mientras tanto mantiene viva la ventana."""
        resultado = {}

        def tarea() -> None:
            try:
                resultado["msg"] = entrenar()
            except Exception as error:  # que un error no tumbe el juego
                resultado["msg"] = f"Error al entrenar: {error}"

        hilo = threading.Thread(target=tarea, daemon=True)
        hilo.start()
        inicio = time.time()
        while hilo.is_alive():
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
            self._dibujar_menu(f"{texto} {time.time() - inicio:.0f} s")
            pygame.time.wait(100)
        return resultado["msg"]

    # ==================================================================
    # ENTRENAMIENTO POR ÁRBOL DE DECISIÓN
    # ==================================================================
    def entrenar_arbol(self) -> str:
        # El árbol hace preguntas sobre una columna a la vez
        # (p. ej. "¿distancia al perseguidor < 120?") hasta llegar a una hoja
        # con la acción. Por eso no hace falta escalar las entradas.
        arbol = make_pipeline(
            self._caracteristicas(),  # variables extra: distancias, direcciones, paredes
            DecisionTreeClassifier(random_state=42),
        )
        # GridSearchCV prueba todas las combinaciones con validación cruzada
        # y se queda con la que mejor imita frames que no vio.
        modelo = GridSearchCV(
            arbol,
            {
                "decisiontreeclassifier__max_depth": [6, 8, 10, 12, 15],  # niveles máximos
                "decisiontreeclassifier__min_samples_leaf": [5, 10, 20, 40],  # frames mínimos por hoja
                "decisiontreeclassifier__criterion": ["gini", "entropy"],  # cómo elige cada pregunta
            },
            cv=GroupKFold(n_splits=3),
            n_jobs=-1,  # usa todos los núcleos del procesador
        )
        return self._entrenar(MODELO_ARBOL, modelo)


    # ENTRENAMIENTO POR RED NEURONAL MULTICAPA (MLP)
  
    def entrenar_mlp(self) -> str:
        # La red combina todas las entradas a la vez con pesos que ajusta
        # por retropropagación. Aprende mejor si las entradas están en la
        # misma escala, así que primero pasan por StandardScaler.
        modelo = make_pipeline(
            self._caracteristicas(),  # variables extra: distancias, direcciones, paredes
            StandardScaler(),  # media 0 y desviación 1 en cada entrada
            MLPClassifier(
                hidden_layer_sizes=(64, 32),  # 2 capas ocultas: 64 y 32 neuronas
                activation="relu",
                solver="adam",
                learning_rate_init=0.001,
                max_iter=150,  # épocas: con 500 imitaba peor los frames nuevos (48 % contra 54 %)
                random_state=42,
            ),
        )
        return self._entrenar(MODELO_MLP, modelo)

    # ---- decisión en modo Auto (la usan los dos modelos) ----
    def decision_auto(self) -> Tuple[int, int]:
        """Devuelve (dx, dy) con la acción que predice el modelo elegido."""
        if self.modelo is None:
            return 0, 0
        s = asdict(self.construir_sample(0, 0))
        x = np.array([[s[c] for c in ENTRADAS_MODELO]])
        accion = int(self.modelo.predict(x)[0])
        return accion_a_dirs(accion)

    # ---- menú ----
    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        titulo = self.fuente.render("MENÚ — Esquivar", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(50 * self.scale)))

        lineas = [
            "M — Manual (reinicia dataset)",
            "T — Entrenar Árbol de decisión",
            "N — Entrenar Red neuronal multicapa (MLP)",
            "A — Auto con Árbol de decisión",
            "R — Auto con Red neuronal (MLP)",
            "C — Exportar CSV",
            "F — Fullscreen",
            "Q — Salir",
            "",
        ]
        x0 = int(60 * self.scale)
        y = int(120 * self.scale)
        for op in lineas:
            self.pantalla.blit(self.fuente_chica.render(op, True, self.BLANCO), (x0, y))
            y += self.fuente_chica.get_linesize() + 4

        y += 10
        self.pantalla.blit(
            self.fuente_chica.render(f"Memoria: {len(self.datos)}", True, self.GRIS),
            (x0, y),
        )

        # Comparación de los dos modelos: precisión y desempeño jugando
        y += self.fuente_chica.get_linesize() + 14
        self.pantalla.blit(
            self.fuente_chica.render("Comparación de modelos:", True, self.BLANCO), (x0, y)
        )
        for tipo in (MODELO_ARBOL, MODELO_MLP):
            y += self.fuente_chica.get_linesize() + 4
            prec = self.precision[tipo]
            if prec is None:
                texto = f"{NOMBRE_MODELO[tipo]}: sin entrenar"
            else:
                st = self.stats[tipo]
                texto = (
                    f"{NOMBRE_MODELO[tipo]}: prueba {prec[1]:.0%} | "
                    f"entrenamiento {prec[0]:.0%} | "
                    f"{st['golpes']} golpes en {st['frames']} frames"
                )
            self.pantalla.blit(self.fuente_chica.render(texto, True, self.GRIS), (x0, y))
        y += self.fuente_chica.get_linesize() + 4

        if msg:
            self.pantalla.blit(
                self.fuente_chica.render(msg, True, self.AMARILLO),
                (x0, y + self.fuente_chica.get_linesize() + 8),
            )
        pygame.display.flip()

    def mostrar_menu(self) -> None:
        msg, self.msg_inicio = self.msg_inicio, ""
        esperando = True
        while esperando and self.corriendo:
            self._dibujar_menu(msg)
            pygame.time.wait(15)  # pausa corta: sin ella el menú usa un núcleo del procesador al 100 %
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
                        self.modo_auto = False
                        self.datos.clear()
                        self.modelo = None
                        self.modelo_activo = None
                        # Los modelos entrenados se conservan (y siguen guardados en modelos/):
                        # solo se reemplazan al volver a entrenar con T o N.
                        self.colisiones = 0
                        self._reset()
                        esperando = False
                    elif e.key in (pygame.K_a, pygame.K_r):
                        # A juega con el árbol de decisión, R con la red neuronal MLP
                        tipo = MODELO_ARBOL if e.key == pygame.K_a else MODELO_MLP
                        if self.modelos[tipo] is None:
                            tecla = "T" if tipo == MODELO_ARBOL else "N"
                            msg = f"Primero entrena: {NOMBRE_MODELO[tipo]} ({tecla})."
                        else:
                            self.modo_auto = True
                            self.modelo_activo = tipo
                            self.modelo = self.modelos[tipo]
                            self._reset()
                            esperando = False
                    elif e.key == pygame.K_t:
                        # Entrenamiento por árbol de decisión
                        msg = self._entrenar_sin_congelar(
                            self.entrenar_arbol, "Entrenando Árbol de decisión..."
                        )
                    elif e.key == pygame.K_n:
                        # Entrenamiento por red neuronal multicapa (MLP)
                        msg = self._entrenar_sin_congelar(
                            self.entrenar_mlp, "Entrenando Red neuronal MLP..."
                        )
                    elif e.key == pygame.K_c:
                        msg = self.exportar_csv()
                    elif e.key == pygame.K_f:
                        self._toggle_fs()
                    elif e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False

    def _toggle_fs(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            self.pantalla = pygame.display.set_mode(
                (info.current_w, info.current_h), pygame.FULLSCREEN
            )
        else:
            self.pantalla = pygame.display.set_mode(self._ventana)
        self.w, self.h = self.pantalla.get_size()
        PANTALLA.update(ancho=self.w, alto=self.h)  # los modelos ven las paredes nuevas
        self.fondo = pygame.transform.smoothscale(self.fondo, (self.w, self.h))
        self._reset()

    def _dibujar(self) -> None:
        self.pantalla.blit(self.fondo, (0, 0))
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2, self.h // 2 - 10), (self.w // 2, self.h // 2 + 10), 1
        )
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2 - 10, self.h // 2), (self.w // 2 + 10, self.h // 2), 1
        )

        self.frame_tick += 1
        if self.frame_tick >= 8:
            self.frame_i = (self.frame_i + 1) % len(self.frames)
            self.frame_tick = 0
        self.pantalla.blit(self.frames[self.frame_i], self.jugador.topleft)

        for i, p in enumerate(self.pelotas):
            self.pantalla.blit(self.ball_img if i % 2 == 0 else self.ball_img2, p.rect.topleft)

        assert self.perseguidor is not None
        pygame.draw.circle(
            self.pantalla,
            (220, 60, 60),
            (int(self.perseguidor.x), int(self.perseguidor.y)),
            int(self.perseguidor.radio),
        )
        pygame.draw.circle(
            self.pantalla,
            (255, 200, 200),
            (int(self.perseguidor.x), int(self.perseguidor.y)),
            int(self.perseguidor.radio),
            3,
        )

        modo = f"AUTO {NOMBRE_MODELO[self.modelo_activo]}" if self.modo_auto else "MANUAL"
        hud = f"[{modo}] {len(self.datos)}  golpes={self.colisiones}"
        self.pantalla.blit(self.fuente_chica.render(hud, True, self.AMARILLO), (10, 8))

    def jugar(self) -> None:
        reloj = pygame.time.Clock()
        while self.corriendo:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_ESCAPE, pygame.K_p):
                        return
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        return
                    if e.key == pygame.K_f:
                        self._toggle_fs()

            keys = pygame.key.get_pressed()
            if self.modo_auto:
                dx, dy = self.decision_auto()
            else:
                dx, dy = self._dir_teclado(keys)
                self.registrar(dx, dy)

            self._mover_jugador(dx, dy)
            self._mover_pelotas()
            self._mover_perseguidor()
            self.frames_vivos += 1
            if self.modo_auto:
                self.stats[self.modelo_activo]["frames"] += 1

            if self._colision():
                self.colisiones += 1
                if self.modo_auto:
                    self.stats[self.modelo_activo]["golpes"] += 1
                self._reset()

            self._dibujar()
            pygame.display.flip()
            reloj.tick(45)

    def loop(self) -> None:
        while self.corriendo:
            self.mostrar_menu()
            if self.corriendo:
                self.jugar()
        pygame.quit()


if __name__ == "__main__":
    Juego().loop()
