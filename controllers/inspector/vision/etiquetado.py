"""
Etiquetado AUTOMÁTICO de parches para el dataset (solo en el mundo de entrenamiento).

Como en simulación se conoce exactamente dónde está cada daño (datos/danos_verdad*.json) y su
forma (canal alfa de la placa de textura), cada parche de 0.5 m x 0.5 m se proyecta al suelo
con la pose REAL del robot (GPS + IMU, permitido aquí porque es generación de datos, no
navegación) y se mide qué fracción de su área cubre el daño.

    fracción ≥ umbral de la clase   -> parche de esa clase
    fracción = 0 (y lejos de daños) -> "sano"
    caso intermedio                 -> ambiguo, se descarta
"""
import json, math, os
import numpy as np
import cv2

UMBRAL = {"fisura": 0.010, "piel_cocodrilo": 0.06, "bache": 0.10}


class Etiquetador:
    def __init__(self, archivo_verdad, carpeta_texturas):
        self.danos = json.load(open(archivo_verdad, encoding="utf-8"))["danos"]
        for d in self.danos:
            img = cv2.imread(os.path.join(carpeta_texturas, f"dano_{d['id']:02d}.png"), cv2.IMREAD_UNCHANGED)
            d["alfa"] = img[:, :, 3] > 100
            d["clase_cnn"] = "fisura" if d["clase"].startswith("fisura") else d["clase"]

    def etiquetar(self, pts_mundo):
        """pts_mundo: (N, 2) puntos de muestreo del parche en coordenadas del mundo."""
        mejor = ("sano", 0.0, None); cerca = False
        for d in self.danos:
            t = d["tam_placa_m"]
            dx, dy = pts_mundo[:, 0] - d["x"], pts_mundo[:, 1] - d["y"]
            if np.min(np.abs(dx)) > t and np.min(np.abs(dy)) > t:
                continue
            c, s = math.cos(-d["yaw"]), math.sin(-d["yaw"])
            u = (c * dx - s * dy) / t + 0.5            # coordenadas en la placa [0, 1]
            v = 0.5 - (s * dx + c * dy) / t
            dentro = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
            if not dentro.any():
                continue
            cerca = True
            a = d["alfa"]; n = a.shape[0]
            frac = a[(v[dentro] * n).astype(int), (u[dentro] * n).astype(int)].sum() / len(pts_mundo)
            if frac >= UMBRAL[d["clase_cnn"]] and frac > mejor[1]:
                mejor = (d["clase_cnn"], float(frac), d["id"])
        if mejor[0] == "sano" and cerca:
            return None                                # ambiguo: toca una placa pero con poco daño
        return mejor
