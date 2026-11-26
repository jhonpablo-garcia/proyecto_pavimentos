"""
ETAPA 1 — Prueba de plataforma y sensores:
  1. Avanza en línea recta 5 m por el carril derecho.
  2. Gira 90° a la izquierda en el sitio y avanza 1.2 m (cambio al carril izquierdo).
  3. Se detiene.
Durante el recorrido registra: odometría (encoders), orientación IMU, GPS (verdad),
un barrido LiDAR, e imágenes de ambas cámaras. Todo va a salidas/etapa1/.

Las etapas siguientes reemplazan esta rutina por la misión completa (EKF + A* + visión).
"""
import csv, json, math, os
import numpy as np
import cv2
from plataforma.base_diferencial import BaseDiferencial, incremento_odometria, integrar, normalizar
from percepcion.sensores import Sensores
import config as C


def ejecutar(robot, carpeta_salidas):
  SALIDA = os.path.join(carpeta_salidas, "etapa1")
  os.makedirs(SALIDA, exist_ok=True)
  dt_ms = int(robot.getBasicTimeStep()); dt = dt_ms / 1000.0
  base = BaseDiferencial(robot)
  sen = Sensores(robot, dt_ms)

  # esperar a que los sensores tengan su primera lectura
  for _ in range(3):
      robot.step(dt_ms)

  # pose inicial conocida (punto de partida de la misión, NO leída del GPS durante la navegación)
  x, y, th = C.POSE_INICIAL
  phi_l0, phi_r0 = sen.encoders()
  yaw0 = sen.yaw_imu()

  V = 0.30                    # m/s
  fases = [("recta", 5.0), ("giro", math.pi / 2), ("recta", 1.2), ("fin", 0)]
  fase, avance, giro_acum = 0, 0.0, 0.0

  registro = open(os.path.join(SALIDA, "odometria_vs_gps.csv"), "w", newline="")
  log = csv.writer(registro)
  log.writerow(["t", "x_odo", "y_odo", "th_odo", "yaw_imu", "x_gps", "y_gps", "lidar_min_m", "sonar_max"])

  t, k_img = 0.0, 0
  guardado_lidar = False
  print("[etapa1] Prueba de plataforma y sensores iniciada")
  while robot.step(dt_ms) != -1:
      t += dt
      # ---------------- odometría con encoders
      phi_l, phi_r = sen.encoders()
      ds, dth = incremento_odometria(phi_l - phi_l0, phi_r - phi_r0)
      phi_l0, phi_r0 = phi_l, phi_r
      x, y, th = integrar(x, y, th, ds, dth)
      yaw = normalizar(sen.yaw_imu() - yaw0)
      xg, yg = sen.gps_verdad()
      rangos, angs = sen.lidar_rangos()

      # ---------------- secuencia de movimientos
      nombre, objetivo = fases[fase]
      if nombre == "recta":
          base.mover(V, 0.0); avance += abs(ds)
          if avance >= objetivo:
              fase += 1; avance = 0.0
      elif nombre == "giro":
          base.mover(0.0, 0.6); giro_acum += dth
          if giro_acum >= objetivo:
              fase += 1; giro_acum = 0.0
      else:
          base.detener()

      log.writerow([f"{t:.3f}", f"{x:.4f}", f"{y:.4f}", f"{th:.4f}", f"{yaw:.4f}",
                    f"{xg:.4f}", f"{yg:.4f}", f"{np.min(rangos):.3f}",
                    f"{max(s.getValue() for s in sen.sonares):.1f}"])

      # ---------------- capturas
      if int(t / 1.0) > k_img and nombre != "fin":
          k_img = int(t / 1.0)
          im = sen.imagen_piso()
          if im is not None:
              cv2.imwrite(os.path.join(SALIDA, f"piso_{k_img:03d}.jpg"), im)
          if k_img % 3 == 0:
              imf = sen.imagen_frontal()
              if imf is not None:
                  cv2.imwrite(os.path.join(SALIDA, f"frontal_{k_img:03d}.jpg"), imf)
      if not guardado_lidar and t > 1.0:
          guardado_lidar = True
          with open(os.path.join(SALIDA, "barrido_lidar.json"), "w") as f:
              json.dump({"pose_odo": [x, y, th], "pose_gps": [xg, yg],
                         "rangos": [None if not np.isfinite(r) else round(float(r), 3) for r in rangos],
                         "angulos": [round(float(a), 4) for a in angs]}, f)

      if nombre == "fin":
          err = math.hypot(x - xg, y - yg)
          print(f"[etapa1] Fin: odometría=({x:.2f}, {y:.2f}, {math.degrees(th):.1f}°) "
                f"GPS=({xg:.2f}, {yg:.2f}) IMU={math.degrees(yaw):.1f}° | error odometría = {100*err:.1f} cm")
          registro.close()
          break

  base.detener()
  while robot.step(dt_ms) != -1:
      pass
