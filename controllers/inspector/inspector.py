"""
Controlador del robot inspector de pavimentos (punto de entrada de Webots).

Arquitectura modular:
    percepcion/      lectura de sensores y procesamiento del LiDAR
    plataforma/      modelo cinemático del robot diferencial y odometría
    localizacion/    EKF (encoders + IMU + LiDAR a postes)
    planificacion/   mapa de ocupación, A*, seguidor Pure Pursuit
    mision/          máquina de estados de la misión
    utilidades/      registro de datos (CSV / JSON)

MODO (se elige en config.py; la variable de entorno INSPECTOR_MODO tiene prioridad):
    "prueba_sensores" -> Etapa 1: recorrido corto de prueba de todos los sensores
    "navegacion"      -> Etapa 2: misión completa de navegación (EKF + A* + evasión), sin visión
    "captura_dataset" -> Etapa 3: misión en el mundo de entrenamiento + captura de parches etiquetados
    "mision"          -> Etapa 5: MISIÓN COMPLETA = navegación + detección de daños (CNN) + seguridad (YOLO)
                         + reporte final (mapa de daños, métricas, PCI según ASTM D6433 y recomendación de intervención)
"""
import math, os, sys, time
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from controller import Robot

robot = Robot()
import config as C          # se importa después de crear el robot: lee --mundo=... de controllerArgs

MODO = os.environ.get("INSPECTOR_MODO", C.MODO)
SALIDAS = os.path.join(AQUI, "salidas")
os.makedirs(SALIDAS, exist_ok=True)

if MODO == "prueba_sensores":
    from mision.prueba_sensores_etapa1 import ejecutar
    ejecutar(robot, SALIDAS)
    sys.exit(0)

# ======================================================================= ETAPA 2: navegación
from plataforma.base_diferencial import BaseDiferencial, normalizar
from plataforma.odometria import Odometria
from percepcion.sensores import Sensores
from percepcion import lidar_procesamiento as LP
from localizacion.ekf import EKF
from planificacion.mapa_ocupacion import MapaOcupacion
from mision.maquina_estados import Mision
from utilidades.registro import Registro

dt_ms = int(robot.getBasicTimeStep()); dt = dt_ms / 1000.0
base = BaseDiferencial(robot)
usar_camaras = MODO in ("captura_dataset", "mision")
sen = Sensores(robot, dt_ms, camaras=usar_camaras)
extras = []
if MODO == "captura_dataset":
    from mision.captura_dataset import CapturaDataset
    extras.append(CapturaDataset(os.path.join(C.RAIZ_PROYECTO, "dataset")))
detector, yolo = None, None
if MODO == "mision":
    from vision.detector_danos import DetectorDanos
    from vision.detector_yolo import DetectorPersonas
    from mision import reporte_danos
    import cv2
    detector, yolo = DetectorDanos(), DetectorPersonas()
    MOSTRAR = C.MOSTRAR_VENTANAS and os.environ.get("INSPECTOR_SIN_VENTANAS") is None
    log_yolo = open(os.path.join(SALIDAS, "detecciones_personas.csv"), "w", encoding="utf-8")
    log_yolo.write("t,confianza,x_rel_m,y_rel_m,x_mundo,y_mundo,confirmada,motivo,accion\n")
    personas, accion_seg, t_libre_seg, n_altos = [], "normal", 0.0, 0
for _ in range(3):
    robot.step(dt_ms)

pose0 = C.POSE_INICIAL
odo = Odometria(*sen.encoders(), pose0)
ekf = EKF(pose0)
yaw_imu0 = sen.yaw_imu()
mapa = MapaOcupacion()
reg = Registro(os.path.join(SALIDAS, "navegacion"), "navegacion.csv",
               ["t", "x_ekf", "y_ekf", "th_ekf", "x_odo", "y_odo", "th_odo", "x_gps", "y_gps",
                "sx", "sy", "postes", "estado", "punto", "v", "w", "ms_ciclo"])
mision = Mision(mapa, reg)

t, k = 0.0, 0
print(f"[navegacion] Misión iniciada: {len(C.RUTA_INSPECCION)} puntos de ruta, avenida de {C.MUNDO['largo']:.0f} m")
while robot.step(dt_ms) != -1:
    t0 = time.perf_counter()
    t += dt; k += 1
    # ---------------- localización: predicción con odometría + corrección IMU
    ds, dth = odo.actualizar(*sen.encoders())
    ekf.predecir(ds, dth)
    ekf.corregir_imu(normalizar(pose0[2] + sen.yaw_imu() - yaw_imu0), C.EKF_SIGMA_IMU)
    rangos, angs = sen.lidar_rangos()
    n_postes = 0
    if k % 2 == 0:                                      # corrección con postes (15 Hz)
        for r, phi in LP.detectar_postes(rangos, angs, C.RADIO_POSTE, x_lidar=C.LIDAR_X):
            x, y, th = ekf.pose
            px, py = x + r * math.cos(th + phi), y + r * math.sin(th + phi)
            cand = min(C.POSTES, key=lambda p: math.hypot(p[0] - px, p[1] - py))
            if math.hypot(cand[0] - px, cand[1] - py) < C.EKF_GATE_POSTE:
                n_postes += ekf.corregir_poste(r, phi, cand, C.EKF_SIGMA_RANGO, C.EKF_SIGMA_RUMBO)
    # ---------------- mapa: integrar LiDAR (7.8 Hz)
    pts, _ = LP.puntos_robot(rangos, angs, C.LIDAR_X)
    pts_w = LP.a_mundo(pts, ekf.pose)
    cambio = False
    if k % 4 == 0:
        cambio = mapa.integrar_lidar(pts_w, t, 4 * dt)
    # ---------------- seguridad: ¿algo NO mapeado (persona, objeto nuevo) justo delante?
    no_mapeados = pts[~mapa.es_mapeado(pts_w)] if len(pts) else pts
    bloq, _ = LP.obstaculo_en_pasillo(no_mapeados, *C.PASILLO_SEGURIDAD)
    # ---------------- misión
    v, w = mision.paso(t, dt, ekf.pose, bloq, cambio)

    # ---------------- visión: daños (CNN) y seguridad (YOLO)
    if detector is not None:
        detector.paso(t, k, sen, ekf.pose)
        if k % C.YOLO_CADA_N_PASOS == 0:
            imf = sen.imagen_frontal()
            if imf is not None:
                personas = [yolo.validar(p, pts) for p in yolo.detectar(imf)]
                cerca = [p for p in personas if p["confirmada"] and abs(p["y_rel"]) < C.PERSONA_ANCHO_PASILLO]
                dmin = min([p["x_rel"] for p in cerca], default=99)
                nueva = "alto" if dmin < C.PERSONA_DIST_ALTO else ("lento" if dmin < C.PERSONA_DIST_LENTO else "normal")
                if nueva == "normal" and accion_seg == "alto":
                    t_libre_seg += C.YOLO_CADA_N_PASOS * dt
                    nueva = "alto" if t_libre_seg < 1.0 else "normal"      # 1 s libre antes de reanudar
                else:
                    t_libre_seg = 0.0
                if nueva == "alto" and accion_seg != "alto":
                    n_altos += 1; reg.evento(t, "alto_persona", distancia_m=dmin)
                    print(f"[seguridad] t={t:6.1f}s persona a {dmin:.1f} m -> ALTO")
                accion_seg = nueva
                for p in personas:
                    xw = yw = ""
                    if p["x_rel"] is not None:
                        xw, yw = detector.cam.robot_a_mundo(p["x_rel"], p["y_rel"], ekf.pose)
                        xw, yw = round(xw, 2), round(yw, 2)
                    log_yolo.write(f"{t:.2f},{p['confianza']},{p['x_rel']},{p['y_rel']},{xw},{yw},{p['confirmada']},{p['motivo']},{accion_seg}\n")
                if MOSTRAR:
                    cv2.imshow("Camara frontal - YOLO personas", yolo.dibujar(imf, personas))
        if accion_seg == "alto":
            v, w = 0.0, 0.0
        elif accion_seg == "lento":
            v, w = 0.5 * v, 0.5 * w
        if MOSTRAR and detector.ultimo is not None and k % 8 == 0:
            ipm, probs = detector.ultimo
            vis = ipm.copy()
            for (f, c, l), p in zip(detector.grilla, probs):
                kk = int(p.argmax())
                if kk:
                    col = reporte_danos.COLOR[C.CLASES[kk]]
                    cv2.rectangle(vis, (c + 3, f + 3), (c + l - 3, f + l - 3), col, 2)
                    cv2.putText(vis, f"{C.CLASES[kk][:5]} {p[kk]:.2f}", (c + 5, f + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            cv2.imshow("Camara de piso - vista cenital + CNN", cv2.resize(vis, None, fx=1.6, fy=1.6))
            cv2.waitKey(1)
    base.mover(v, w)

    xg, yg = sen.gps_verdad()
    for ex in extras:                 # módulos adicionales (captura de dataset / visión)
        ex.paso(t, k, sen, (xg, yg, sen.yaw_imu()))
    if k % 4 == 0:
        x, y, th = ekf.pose
        reg.fila([round(t, 3), x, y, th, odo.x, odo.y, odo.th, xg, yg,
                  math.sqrt(ekf.P[0, 0]), math.sqrt(ekf.P[1, 1]), n_postes, mision.estado, mision.k,
                  v, w, (time.perf_counter() - t0) * 1000])
    if mision.estado == "FIN":
        x, y, _ = ekf.pose
        e_ekf = math.hypot(x - xg, y - yg); e_odo = math.hypot(odo.x - xg, odo.y - yg)
        print(f"[navegacion] FIN en {t:.1f} s | recorrido {mision.distancia:.1f} m | "
              f"replanificaciones {mision.replanificaciones} | esperas {mision.esperas} | "
              f"error final EKF {100 * e_ekf:.1f} cm vs odometría {100 * e_odo:.1f} cm")
        import cv2
        cv2.imwrite(os.path.join(SALIDAS, "navegacion", "mapa_final.png"), cv2.resize(mapa.imagen(), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        for ex in extras:
            ex.cerrar()
        if detector is not None:
            log_yolo.close()
            det, met = reporte_danos.generar(detector, os.path.join(SALIDAS, "inspeccion"))
            print(f"[inspeccion] {met['detecciones']} daños detectados | VP={met['VP']} FP={met['FP']} FN={met['FN']} | "
                  f"precisión={met['precision']:.2f} recall={met['recall']:.2f} (observables {met['recall_observables']:.2f}) "
                  f"F1={met['f1']:.2f} | clase correcta={met['exactitud_clase']:.2f} | error ubicación={met['error_ubicacion_medio_m']:.2f} m")
            print(f"[inspeccion] visión {np.mean(detector.ms):.1f} ms/imagen | YOLO {np.mean(yolo.ms):.1f} ms/imagen | altos por persona: {n_altos}")
            # ---------- evaluación PCI (ASTM D6433) con los daños detectados
            from pci import calculo_pci
            res_pci = calculo_pci.generar(det, C.MUNDO, os.path.join(SALIDAS, "pci"))
            calculo_pci.imprimir(res_pci)
        reg.cerrar({"tiempo_s": round(t, 1), "distancia_m": round(mision.distancia, 1),
                    "replanificaciones": mision.replanificaciones, "esperas": mision.esperas,
                    "descubierto": np.argwhere(mapa.descubierto > 0).tolist()})
        break
    if k % 625 == 0:
        x, y, _ = ekf.pose
        print(f"[navegacion] t={t:6.1f}s  punto {mision.k}/{len(C.RUTA_INSPECCION)}  estado={mision.estado:10s} "
              f"err EKF={100 * math.hypot(x - xg, y - yg):5.1f} cm  odo={100 * math.hypot(odo.x - xg, odo.y - yg):6.1f} cm")

base.detener()
while robot.step(dt_ms) != -1:
    pass
