"""
Procesamiento del barrido LiDAR:
  - conversión de rangos a puntos en el marco del robot y del mundo
  - agrupamiento (clustering) de puntos consecutivos
  - extracción de postes (objetos delgados ≈ cilindros de 0.2 m de diámetro)
  - pasillo de seguridad: ¿hay algo justo delante del robot?
"""
import math
import numpy as np


def puntos_robot(rangos, angulos, x_lidar=0.0):
    """Puntos en el marco del ROBOT (el LiDAR está desplazado x_lidar hacia adelante)."""
    ok = np.isfinite(rangos)
    return np.stack([x_lidar + rangos[ok] * np.cos(angulos[ok]), rangos[ok] * np.sin(angulos[ok])], 1), ok


def a_mundo(pts, pose):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return np.stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]], 1)


def clusters(rangos, angulos, salto=0.15):
    """Agrupa rayos consecutivos con retorno cuyo salto entre puntos sea < `salto` m."""
    n = len(rangos); grupos, actual = [], []
    prev = None
    for i in range(n):
        if not np.isfinite(rangos[i]):
            if actual: grupos.append(actual); actual = []
            prev = None; continue
        p = (rangos[i] * math.cos(angulos[i]), rangos[i] * math.sin(angulos[i]))
        if prev is not None and math.hypot(p[0] - prev[0], p[1] - prev[1]) > salto:
            grupos.append(actual); actual = []
        actual.append((i, p)); prev = p
    if actual: grupos.append(actual)
    # el barrido es circular: unir el último con el primero si se tocan
    if len(grupos) > 1 and grupos[0][0][0] == 0 and grupos[-1][-1][0] == n - 1:
        a, b = grupos[0][0][1], grupos[-1][-1][1]
        if math.hypot(a[0] - b[0], a[1] - b[1]) <= salto:
            grupos[0] = grupos.pop() + grupos[0]
    return grupos


def detectar_postes(rangos, angulos, radio=0.10, ancho_max=0.32, max_rango=9.0, x_lidar=0.0):
    """Devuelve [(r, φ)] del CENTRO de cada objeto delgado (candidato a poste), medidos
    desde el centro del robot."""
    salida = []
    for g in clusters(rangos, angulos):
        pts = np.array([p for _, p in g])
        if len(pts) < 2:
            continue
        ancho = np.linalg.norm(pts[0] - pts[-1])
        c = pts.mean(0); r = np.linalg.norm(c)
        if ancho > ancho_max or r > max_rango:
            continue
        c = c * (r + radio * 0.8) / r           # los puntos están en la cara visible del cilindro
        c[0] += x_lidar                         # marco del LiDAR -> marco del robot
        salida.append((float(np.hypot(*c)), math.atan2(c[1], c[0])))
    return salida


def obstaculo_en_pasillo(pts, x_min, x_max, medio_ancho):
    """pts: puntos (marco del robot) que NO pertenecen a obstáculos ya mapeados."""
    if len(pts) == 0:
        return False, float("inf")
    m = (pts[:, 0] > x_min) & (pts[:, 0] < x_max) & (np.abs(pts[:, 1]) < medio_ancho)
    return bool(m.any()), float(pts[m, 0].min()) if m.any() else float("inf")
