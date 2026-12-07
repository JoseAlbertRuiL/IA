# 3. CNN de desastres naturales

- `extraer_dataset.py`: saca cuadros de los videos a `dataset/<clase>/` (carpeta ignorada por git). Para agregar un video, añade una línea en `VIDEOS` y sus tramos en `TOMAS`.
- `CNNriesgo.ipynb`: entrena la CNN a partir del `CNNriesgo` del profe. Solo usa CNN, sin modelos preentrenados. Por defecto guarda un **candidato** (`../modelos/desastres_candidato.keras`) y no toca el modelo activo; para reemplazarlo hay que poner `REEMPLAZAR_ACTIVO = True`.
- `../4_tiempo_real/desastres_tiempo_real.py` carga `../modelos/desastres.keras`: clasifica la escena completa cada 3 cuadros, promedia las últimas 3 predicciones y muestra "No seguro" si la confianza es menor a 50 %.

Clases: deslave, incendio, terremoto, tornado y tsunami. La carpeta `ninguno` (escenas sin desastre) existe pero no se usa: con 4 carreteras no aprendió nada útil (`CLASES_EXCLUIR` en el notebook).

## Modelo activo (2026-12-06)

Entrenado con *label smoothing* (0.1), recorte de gradiente y los videos de terremoto del 2026-12-02. Se excluye el segundo video de tsunami (lugares `v06`-`v12`, `LUGARES_EXCLUIR` en el notebook): varias de sus escenas son oleaje de tormenta y hacían que la red confundiera tsunami con deslave.

| Prueba (tiempo real, cada 3 cuadros, promedio de 3) | Modelo del 29 nov | **Activo** |
|---|---|---|
| `Videonuevo.mp4` (no está en el entrenamiento), sin umbral | 86.2 % | **90.3 %** |
| `Videonuevo.mp4` con su umbral (0.80 antes, 0.50 ahora): responde / acierta cuando responde | 80 % / 91.7 % | **94 % / 93.4 %** |
| `sin nombre.mp4` (está en el entrenamiento) | 99.7 % | 97.8 % (terremoto 93 %: a veces dice tornado) |

**Ojo:** `Videonuevo.mp4` se usó para elegir este modelo y su umbral, así que el 90 % es algo optimista. Para confirmarlo hace falta otro video de prueba que no se use para entrenar ni para decidir.

## Lo que se aprendió

- **Lugares no vistos** (prueba de 4 rondas, cada lugar se prueba sin haberse visto): con *label smoothing* 49 % de aciertos, sin él 39 %.
- **Terremoto en interiores no funciona**: las cámaras de seguridad de oficinas dan 0 % con lugares nuevos, porque un cuadro suelto de una oficina temblando se ve igual que una oficina normal. Hacen falta escenas donde el daño se vea en un solo cuadro (edificios cayendo, escombros, grietas).
- **Con lugares nuevos, el porcentaje de confianza dice poco**: con 90 % o más acierta 59 %. Solo es confiable en escenas parecidas a las del entrenamiento.
- **El código del profe con los cambios mínimos** (1 capa convolucional, sin aumento de datos) acierta 99.6 % en `sin nombre.mp4` pero 46 % en `Videonuevo.mp4` (0 % en deslave y tsunami): memoriza las tomas que vio.
