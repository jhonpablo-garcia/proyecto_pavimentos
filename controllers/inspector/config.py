"""
Configuración central del robot inspector.

Todo lo que el robot "sabe" antes de salir está aquí: geometría del robot, mapa
conocido de la vía (sardineles, autos estacionados, postes), puntos de la ruta de
inspección y parámetros de cada módulo. Los conos de obra NO están en el mapa:
el robot debe descubrirlos con el LiDAR y replanificar (obstáculos no modelados).
"""

# ---------------------------------------------------------------- modo de ejecución
# "prueba_sensores": recorrido corto de prueba (Etapa 1)
# "navegacion":      misión completa con EKF + A* + evasión de obstáculos (Etapa 2)
# "captura_dataset": misión + captura automática de parches etiquetados (Etapa 3, mundo de entrenamiento)
# "mision":          MISIÓN COMPLETA: navegación + daños (CNN) + seguridad (YOLO) + reporte (Etapa 5)
MODO = "mision"
MOSTRAR_VENTANAS = True       # ventanas de OpenCV con lo que ve el robot (cámaras + CNN + YOLO)

# ---------------------------------------------------------------- perfil de ejecución
# "pc": máxima calidad | "laptop": menos carga (cámaras más pequeñas, IA menos frecuente)
PERFIL = "laptop"

# ---------------------------------------------------------------- mapa conocido (lo genera herramientas/generar_mundo.py)
import json as _json, os as _os, sys as _sys
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# El mundo pasa su nombre en controllerArgs: "--mundo=via_huancayo" o "--mundo=via_entrenamiento"
NOMBRE_MUNDO = next((a.split("=", 1)[1] for a in _sys.argv if a.startswith("--mundo=")), "via_huancayo")
SUFIJO_MUNDO = "" if NOMBRE_MUNDO == "via_huancayo" else "_" + NOMBRE_MUNDO.replace("via_", "")
RAIZ_PROYECTO = _RAIZ
with open(_os.path.join(_RAIZ, "datos", f"mundo{SUFIJO_MUNDO}.json"), encoding="utf-8") as _f:
    MUNDO = _json.load(_f)
ARCHIVO_DANOS_VERDAD = _os.path.join(_RAIZ, "datos", f"danos_verdad{SUFIJO_MUNDO}.json")   # SOLO evaluación
CARPETA_TEXTURAS_DANOS = _os.path.join(_RAIZ, "worlds", "textures", MUNDO["carpeta_danos"])

MEDIO_ANCHO_CALZADA = MUNDO["ancho_calzada"] / 2          # 3.5 m: fuera de esto hay vereda (no transitable)
VIA_X = (MUNDO["x_min"] - 1.0, MUNDO["x_max"] + 1.0)
VIA_Y = (-4.6, 4.6)
AUTOS = [tuple(a) for a in MUNDO["autos"]]                # (xmin, xmax, ymin, ymax) autos estacionados
POSTES = [tuple(p) for p in MUNDO["postes"]]              # postes de alumbrado (referencias del EKF)
RADIO_POSTE = MUNDO["radio_poste"]
# Los conos de la zona de obra NO están en el mapa: el robot debe descubrirlos con el LiDAR.

# ---------------------------------------------------------------- misión de inspección
POSE_INICIAL = tuple(MUNDO["base"])                       # base de partida (x, y, θ) conocida
Y_CARRIL_DER, Y_CARRIL_IZQ = -1.75, 1.75                  # centro de cada carril
PASO_PUNTOS = 12.0                                        # m entre puntos de ruta (planificación por tramos)


def _ruta():
    x0, x1 = MUNDO["x_min"] + 3.0, MUNDO["x_max"] - 3.0
    ida = [(round(float(x), 2), Y_CARRIL_DER) for x in _rango(POSE_INICIAL[0] + PASO_PUNTOS, x1)]
    vuelta = [(round(float(x), 2), Y_CARRIL_IZQ) for x in _rango(x1, x0, -PASO_PUNTOS)]
    return ida + vuelta + [(POSE_INICIAL[0], POSE_INICIAL[1])]


def _rango(a, b, paso=PASO_PUNTOS):
    out, x = [], a
    while (x < b) if paso > 0 else (x > b):
        out.append(x); x += paso
    return out + [b]


# Ida por el carril derecho (y = −1.75), vuelta por el izquierdo (y = +1.75) y regreso a la base
RUTA_INSPECCION = _ruta()

# ---------------------------------------------------------------- cámara de inspección (ver worlds/*.wbt)
CAM_PISO = dict(x=0.12, z=0.85 + 0.0975,   # posición respecto al suelo (el origen del robot está a 0.0975 m)
                pitch=0.9, fov=1.3, ancho=640, alto=480)
# Zona del pavimento que se transforma a vista cenital (IPM), en el marco del robot
IPM_X = (0.55, 1.75)          # m delante del centro del robot
IPM_Y = (-0.75, 0.75)         # m a izquierda (+) y derecha (−)
IPM_PXM = 200                 # píxeles por metro de la vista cenital (5 mm/píxel)
PARCHE_M = 0.5                # lado del parche que clasifica la CNN (0.5 m x 0.5 m)
CLASES = ["sano", "fisura", "piel_cocodrilo", "bache"]

# ---------------------------------------------------------------- cámara frontal y seguridad (YOLO)
CAM_FRONTAL = dict(x=0.2, z=0.45 + 0.0975, pitch=0.12, fov=1.1, ancho=640, alto=480)
YOLO_CONF = 0.40              # confianza mínima de "persona"
YOLO_CADA_N_PASOS = 6 if PERFIL == "laptop" else 4      # 5.2 Hz / 7.8 Hz
PERSONA_DIST_ALTO = 3.5       # m: persona delante a menos de esto -> el robot se detiene
PERSONA_DIST_LENTO = 6.0      # m: persona a menos de esto -> velocidad reducida
PERSONA_ANCHO_PASILLO = 1.6   # m a cada lado del eje del robot
# Validación de cada detección de YOLO antes de frenar (evita falsos positivos):
ALTURA_PERSONA = 1.7          # m: alto esperado de una persona de pie
ALTURA_MIN_FRACCION = 0.35    # la caja debe medir al menos 35 % del alto esperado a esa distancia
LIDAR_CONFIRMA_RADIO = 0.7    # m: el LiDAR debe ver un objeto 3D a menos de esto de los pies estimados

# ---------------------------------------------------------------- odometría / EKF
# Webots no modela deslizamiento de ruedas: para que el problema de localización sea
# realista se emulan imperfecciones típicas de encoders reales (ruido de lectura y
# error de calibración del radio de una rueda). Poner en 0 para la odometría ideal.
RUIDO_ENCODER = 0.01            # σ relativo del incremento de cada rueda (1 %)
ERROR_CALIB_RUEDA_DER = 0.0002  # la rueda derecha real es 0.02 % mayor que la nominal (desgaste)
EKF_SIGMA_IMU = 0.01            # rad
EKF_SIGMA_RANGO = 0.04          # m (LiDAR a postes)
EKF_SIGMA_RUMBO = 0.02          # rad
EKF_GATE_POSTE = 0.6            # m: distancia máxima para asociar una detección a un poste
LIDAR_X = 0.12                  # m: el LiDAR está 12 cm delante del centro del robot (extensionSlot)

# ---------------------------------------------------------------- mapa y planificación
RESOLUCION = 0.10               # m por celda
RADIO_ROBOT = 0.30              # m (círculo que circunscribe al Pioneer 3-DX)
MARGEN_SEGURIDAD = 0.08         # m adicionales de inflado
RADIO_COSTO_SUAVE = 0.6         # m: zona de costo creciente cerca de obstáculos
PERSISTENCIA_ESTATICO = 3.0     # s observando la misma celda -> obstáculo estático nuevo
                                # (un peatón que camina cubre una celda < 1.5 s: no se confunde)
OLVIDO_DINAMICO = 0.8           # s sin ver una celda -> se libera

# ---------------------------------------------------------------- seguimiento de trayectoria
V_CRUCERO = 0.40                # m/s
W_MAX = 1.0                     # rad/s
LOOKAHEAD = 0.45                # m (pure pursuit)
TOL_LLEGADA = 0.20              # m
PASILLO_SEGURIDAD = (0.25, 0.95, 0.40)   # x_min, x_max, medio ancho (m) delante del robot
ESPERA_MAX = 8.0                # s detenido antes de replanificar
