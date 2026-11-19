Análisis del dataset
Estructura: 1500 filas y 9 columnas (id, usuario, comentario, categoria, sentimiento, puede_votar, cuenta_verificada, dias_cuenta, voto).

1. Hay columnas redundantes y con fuga de etiqueta
sentimiento sale directamente de categoria: queja y en_contra_restriccion son siempre negativo, a_favor_restriccion siempre positivo, y explica_regla y neutro_pregunta siempre neutro. No aporta información.
puede_votar=0 siempre trae voto=sin_permiso y cuenta_verificada=0. Si intentas predecir puede_votar, la columna voto ya te da la respuesta.
Todos los comentarios queja vienen de usuarios que no pueden votar. Un clasificador aprende "queja = no puede votar" en lugar de la regla real.
2. El texto es sintético y repetitivo
Cada categoría tiene unas 8 a 12 frases base que solo cambian en el final ("", ., ..., !, ??,  pls,  #voto,  #encuesta). Faltan paráfrasis, errores ortográficos naturales, ironía y negaciones. Un modelo entrenado aquí memoriza frases. Si separas train y test al azar, la misma frase acaba en los dos conjuntos y la exactitud sale inflada.

3. La regla que de verdad decide quién vota
Con los datos se ajusta casi perfecto esta regla:


puede_votar = cuenta_verificada == 1  OR  dias_cuenta > 32
Ningún usuario sin permiso tiene más de 32 días ni está verificado.
Algunas cuentas verificadas votan con 1 día (ids 520, 611, 754, 1096, 1406).
Algunas cuentas no verificadas votan si son antiguas (ids 2, 9, 17, 27, 36…).
Hay un caso atípico, el id 183: cuenta no verificada, 1 día de antigüedad, y aun así puede votar. Es ruido o un error de etiqueta.
4. Lo que dicen los comentarios contradice los datos
Lo que afirma el comentario	Lo que muestran los datos
"solo cuentas verificadas pueden votar"	Muchas cuentas no verificadas votan
"necesitas más de 30 días"	Hay cuentas de 31 y 32 días a las que se les niega el voto (ids 489, 246, 198, 446, 759) y cuentas de 1 día que votan
"hay que tener correo institucional", "solo alumnos activos del semestre", "si eres sospechoso de bot"	Ninguna de esas variables existe en el dataset
O sea, con estos datos no se puede sustentar la regla: los comentarios la describen de cinco formas distintas y solo dos de esas variables (verificación y antigüedad) aparecen como columnas.

5. Postura y voto son coherentes
Entre quienes sí pueden votar, nadie de a_favor_restriccion vota abrir_voto_a_todos y nadie de en_contra_restriccion vota a_favor_de_restringir. Las únicas mezclas son con abstencion. Para análisis de postura esto es útil, aunque es demasiado limpio para ser realista.

Qué corpus necesitas para sustentar quién puede votar
Corpus normativo (la fuente de verdad): el reglamento con versión y fecha, y cada requisito con su umbral exacto. Por ejemplo: "verificado o más de 30 días", "rol ∈ {alumno activo, staff}", "correo @institución". Sin este documento no hay contra qué validar.

Padrón de elegibilidad por usuario, separado de los comentarios:
user_id, rol, semestre_activo, correo_institucional, cuenta_verificada, fecha_alta, flag_bot, puede_votar, motivo_denegacion, fecha_evaluacion.
El motivo_denegacion (antigüedad, sin verificar, bot…) es lo que permite explicar cada decisión.

Bitácora de intentos de voto: user_id, timestamp, resultado (ok/403), regla_aplicada. Respalda quejas como "me sale 403" o "intenté tres veces".

Casos frontera a propósito: cuentas de 29, 30, 31 y 32 días, cuentas verificadas con 0 días, cuentas antiguas sin verificar, staff sin correo institucional. Ahora mismo solo hay casos frontera por accidente, y algunos se contradicen.

Corpus de texto más rico y bien anotado:

Comentarios reales o paráfrasis variadas en lugar de plantillas.
Al menos dos anotadores por comentario, con acuerdo medido (kappa de Cohen).
Etiquetas separadas para postura, tipo (queja, pregunta o explicación) y ¿la afirmación sobre la regla es correcta según el reglamento?. Esta última es la que conecta el texto con la regla.
Usuarios elegibles que también se quejen, para romper la correlación entre queja y falta de permiso.
Reglas de modelado: no uses voto ni sentimiento como entradas para predecir puede_votar, y separa train y test por frase base, no por fila.

Script para sacar los números exactos
Guarda el CSV y corre esto:


import pandas as pd
df = pd.read_csv("comentarios_no_todos_pueden_votar.csv")

print(df[["categoria","sentimiento","voto","puede_votar"]].apply(pd.Series.value_counts))
print(pd.crosstab(df.categoria, df.voto))
print(pd.crosstab(df.categoria, df.sentimiento))          # mapeo 1:1

regla = (df.cuenta_verificada == 1) | (df.dias_cuenta > 32)
print("Coincidencia de la regla:", (regla == df.puede_votar.astype(bool)).mean())
print(df[regla != df.puede_votar.astype(bool)])          # excepciones (id 183)

df["plantilla"] = df.comentario.str.replace(r"(\.\.\.|\?\?|[.!]| pls| #\w+)$", "", regex=True).str.strip()
print("Frases base únicas:", df.plantilla.nunique())
Si quieres, también te genero un corpus sintético mejorado con el padrón separado, los casos frontera y textos más variados.