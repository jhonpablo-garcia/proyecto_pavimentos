"""
Geometría de la cámara de inspección y vista cenital (IPM, Inverse Perspective Mapping).

Modelo de cámara estenopeica (pinhole). En Webots la cámara mira a lo largo de su eje +x,
con +y a la izquierda y +z hacia arriba de la imagen. Está inclinada `pitch` rad hacia el suelo.

    f  = (W/2) / tan(FOV/2)                       distancia focal en píxeles
    Punto del suelo P (marco del robot, z = −h_origen) -> marco de cámara: Pc = Rᵀ (P − C)
    u = cx − f · Pc_y / Pc_x          v = cy − f · Pc_z / Pc_x

Como el pavimento es un plano, la relación imagen <-> suelo es una HOMOGRAFÍA: con 4 puntos
del suelo y sus píxeles se obtiene H y se "endereza" la imagen a una vista desde arriba con
escala métrica (IPM_PXM píxeles por metro). En esa vista se pueden medir largos y áreas.
"""
import math
import numpy as np
import cv2
import config as C


class CamaraPiso:
    def __init__(self, p=C.CAM_PISO):
        self.W, self.H = p["ancho"], p["alto"]
        self.f = (self.W / 2) / math.tan(p["fov"] / 2)
        self.cx, self.cy = (self.W - 1) / 2, (self.H - 1) / 2
        th = p["pitch"]
        self.R = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        self.Cpos = np.array([p["x"], 0.0, p["z"]])          # respecto al suelo
        # vista cenital: filas = x (lejos arriba), columnas = y (izquierda = +y)
        self.pxm = C.IPM_PXM
        self.ipm_h = int(round((C.IPM_X[1] - C.IPM_X[0]) * self.pxm))
        self.ipm_w = int(round((C.IPM_Y[1] - C.IPM_Y[0]) * self.pxm))
        esquinas_suelo = [(C.IPM_X[1], C.IPM_Y[1]), (C.IPM_X[1], C.IPM_Y[0]),
                          (C.IPM_X[0], C.IPM_Y[0]), (C.IPM_X[0], C.IPM_Y[1])]
        src = np.float32([self.suelo_a_pixel(x, y) for x, y in esquinas_suelo])
        dst = np.float32([[0, 0], [self.ipm_w - 1, 0], [self.ipm_w - 1, self.ipm_h - 1], [0, self.ipm_h - 1]])
        self.Hm = cv2.getPerspectiveTransform(src, dst)
        # máscara de la zona de la vista cenital que realmente está dentro de la imagen
        uno = np.full((self.H, self.W), 255, np.uint8)
        self.mascara_valida = cv2.warpPerspective(uno, self.Hm, (self.ipm_w, self.ipm_h)) > 0

    def suelo_a_pixel(self, x, y):
        Pc = self.R.T @ (np.array([x, y, 0.0]) - self.Cpos)
        return self.cx - self.f * Pc[1] / Pc[0], self.cy - self.f * Pc[2] / Pc[0]

    def ipm(self, img_bgr):
        return cv2.warpPerspective(img_bgr, self.Hm, (self.ipm_w, self.ipm_h), flags=cv2.INTER_LINEAR)

    def ipm_a_robot(self, fila, col):
        """Píxel (fila, col) de la vista cenital -> (x, y) en el marco del robot [m]."""
        return C.IPM_X[1] - (fila + 0.5) / self.pxm, C.IPM_Y[1] - (col + 0.5) / self.pxm

    @staticmethod
    def robot_a_mundo(x, y, pose):
        X, Y, th = pose
        return X + x * math.cos(th) - y * math.sin(th), Y + x * math.sin(th) + y * math.cos(th)

    def parches(self, paso_m=None):
        """Rejilla de parches cuadrados (PARCHE_M) totalmente dentro de la zona válida.
        Devuelve [(f0, c0, lado_px)]."""
        lado = int(C.PARCHE_M * self.pxm); paso = int((paso_m or C.PARCHE_M) * self.pxm)
        out = []
        for f0 in range(0, self.ipm_h - lado + 1, paso):
            for c0 in range(0, self.ipm_w - lado + 1, paso):
                if self.mascara_valida[f0:f0 + lado, c0:c0 + lado].mean() > 0.995:
                    out.append((f0, c0, lado))
        return out
