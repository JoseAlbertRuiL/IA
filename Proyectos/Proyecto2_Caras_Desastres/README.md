# Proyecto 2. Caras y desastres naturales en tiempo real

Un video (o la cámara) se recorre cuadro a cuadro:

- **Caras:** Haar Cascade recorta cada rostro y una CNN dice cuál de las 5 personas es.
- **Desastre:** otra CNN clasifica la escena completa y dice qué desastre está pasando. No se hace tracking.

## Estructura

| Carpeta | Apartado | Estado |
|---|---|---|
| `1_captura_caras/` | Captura de rostros con Haar Cascade (`haarcascade.py`, `captura_avanzada.py`) y dataset de 5 personas | Listo |
| `2_cnn_caras/` | `CNN_caras.ipynb`: notebook de `Clases/CNN_Sportimages/CNN.ipynb` adaptado a caras | Listo |
| `3_cnn_desastres/` | `extraer_dataset.py` y `CNNriesgo.ipynb`: CNN de desastres a partir de cuadros de video | Listo para `sin nombre.mp4`; con videos nuevos falla (ver su README) |
| `4_tiempo_real/` | `tiempo_real.py`: caras (Haar + CNN). `desastres_tiempo_real.py`: desastres (CNN). Son programas separados | Listos |
| `modelos/` | Modelos entrenados (`.keras`) y nombres de las clases (`.json`) | — |
| `comun.py` | Preprocesamiento compartido por el entrenamiento y el tiempo real | — |

## Cómo usarlo

Desde la raíz del repositorio, con el entorno `.venv`:

```powershell
.venv\Scripts\python.exe -m pip install -r Proyectos\Proyecto2_Caras_Desastres\requirements.txt

# 1. (Opcional) capturar más caras: edita persona/fuente/cada al inicio del script
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\1_captura_caras\haarcascade.py

# 2. Entrenar la CNN de caras: abre el notebook y ejecuta todas las celdas
#    (o sin abrirlo:)
cd Proyectos\Proyecto2_Caras_Desastres\2_cnn_caras
..\..\..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace CNN_caras.ipynb
cd ..\..

# 3. Tiempo real: edita `fuente` (0 = cámara o la ruta de un video). ESC para salir
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\4_tiempo_real\tiempo_real.py

# 4. Desastres en tiempo real (programa aparte, sin caras). ESC para salir
.venv\Scripts\python.exe Proyectos\Proyecto2_Caras_Desastres\4_tiempo_real\desastres_tiempo_real.py
```

## Decisiones importantes

- **Mismo preprocesamiento al entrenar y en video.** `comun.preparar_cara` recibe el recorte en RGB, toma el 60 % central y lo reduce a 64×64. El video de OpenCV viene en BGR y se convierte a RGB antes de pasarlo a la CNN.
- **Mismos parámetros de Haar que en la captura:** `detectMultiScale(gray, 1.3, 5)` sobre cuadros reducidos a 720 px.
- **Separación por bloques.** Los recortes consecutivos son casi iguales, así que el test usa el último 15 % de cada persona y no fotos al azar.
- **Umbral de 0.70.** Si la CNN no está segura, la cara se marca como "desconocido" en rojo.
- **Desastres suavizados.** La escena se clasifica cada 3 cuadros y se promedian las últimas 3 predicciones. Con un video, se saltan cuadros para mantener su velocidad normal.

## Resultados de la CNN de caras

| Prueba | Resultado |
|---|---|
| Test (último 15 % de cada persona, 664 imágenes) | 100 % de aciertos |
| Cara de una persona pegada sobre el fondo de otra | Dice el dueño de la **cara** 76 % y el del **fondo** 13 % |
| `tiempo_real.py` con un video de prueba (50 cuadros, 2 caras por cuadro) | 100 de 100 caras nombradas bien |

**Por qué el recorte es del 60 %.** Cada persona se grabó con un fondo de un color distinto. Con el 80 % central, la red también tenía 100 % en test, pero al cambiarle el fondo decía el dueño del fondo el 78 % de las veces: había aprendido el fondo, no la cara. La prueba está al final del notebook.

**Limitación.** El test viene del mismo video que el entrenamiento, así que el 100 % es optimista. Para que funcione bien con videos nuevos, conviene capturar a cada persona en 2 o 3 videos o lugares distintos (con `cada = 10` o más) y volver a entrenar.
