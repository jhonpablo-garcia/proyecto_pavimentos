"""
Detector de daños del pavimento durante la misión (Etapa 5).

Cada ~0.25 s:
  1. imagen de la cámara de piso -> vista cenital (IPM, escala métrica)
  2. la vista se pega en un ORTOMOSAICO de toda la calzada usando la pose del EKF
     (una "foto aérea" continua del pavimento, 100 px/m)
  3. la CNN clasifica parches de 0.5 m (paso 0.25 m); cada predicción VOTA en una rejilla del
     mundo (celdas de 0.25 m) -> un daño se confirma cuando varias vistas coinciden
Al final de la misión:
  4. las celdas con daño se agrupan (componentes conexas) -> un daño = un grupo, con su clase
     (votación), confianza, posición en el mundo
  5. el pipeline OpenCV mide cada daño sobre el ortomosaico: longitud (fisuras) o área (baches,
     piel de cocodrilo)
Salida: lista de detecciones (clase, confianza, x, y, medidas) -> CSV/JSON.
"""
import math, time
import numpy as np
import cv2
import config as C
from vision.camara_ipm import CamaraPiso
from vision.clasificador_cnn import ClasificadorCNN
from vision import pipeline_opencv as PO

CELDA = 0.25            # m (rejilla de votos)
MOSAICO_PXM = 100       # px/m del ortomosaico
CADA_N_PASOS = 8        # 0.256 s
PROB_MIN = 0.55         # probabilidad media de daño para aceptar una celda
VISTAS_MIN = 3


class DetectorDanos:
    def __init__(self):
        self.cam = CamaraPiso()
        self.cnn = ClasificadorCNN()
        self.x0, self.x1 = C.VIA_X; self.y0, self.y1 = -C.MEDIO_ANCHO_CALZADA, C.MEDIO_ANCHO_CALZADA
        self.nx = int((self.x1 - self.x0) / CELDA); self.ny = int((self.y1 - self.y0) / CELDA)
        self.votos = np.zeros((self.ny, self.nx, len(C.CLASES)), np.float32)
        self.vistas = np.zeros((self.ny, self.nx), np.int32)
        self.mw = int((self.x1 - self.x0) * MOSAICO_PXM); self.mh = int((self.y1 - self.y0) * MOSAICO_PXM)
        self.mosaico = np.zeros((self.mh, self.mw, 3), np.uint8)
        self.cubierto = np.zeros((self.mh, self.mw), np.uint8)
        self.grilla = self.cam.parches(0.25)
        self.ms = []; self.n_imagenes = 0
        self.ultimo = None                     # (ipm, probs, parches) para mostrar en pantalla

    # ------------------------------------------------------------ durante la misión
    def paso(self, t, k, sen, pose):
        if k % CADA_N_PASOS:
            return
        img = sen.imagen_piso()
        if img is None:
            return
        t0 = time.perf_counter()
        ipm = self.cam.ipm(img); self.n_imagenes += 1
        self._pegar_mosaico(ipm, pose)
        parches = [ipm[f:f + l, c:c + l] for f, c, l in self.grilla]
        probs = self.cnn.predecir(parches)
        for (f, c, l), p in zip(self.grilla, probs):
            xr, yr = self.cam.ipm_a_robot(f + l / 2, c + l / 2)
            xw, yw = self.cam.robot_a_mundo(xr, yr, pose)
            i, j = int((yw - self.y0) / CELDA), int((xw - self.x0) / CELDA)
            if 0 <= i < self.ny and 0 <= j < self.nx:
                self.votos[i, j] += p; self.vistas[i, j] += 1
        self.ultimo = (ipm, probs)
        self.ms.append((time.perf_counter() - t0) * 1000)

    def _pegar_mosaico(self, ipm, pose):
        # transformación afín IPM (fila, col) -> mosaico (u, v) usando la pose estimada
        X, Y, th = pose; c, s = math.cos(th), math.sin(th)
        def m(f, col):
            xr, yr = self.cam.ipm_a_robot(f, col)
            xw, yw = X + c * xr - s * yr, Y + s * xr + c * yr
            return [(xw - self.x0) * MOSAICO_PXM, (self.y1 - yw) * MOSAICO_PXM]
        h, w = ipm.shape[:2]
        src = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
        dst = np.float32([m(0, 0), m(0, w - 1), m(h - 1, 0)])
        A = cv2.getAffineTransform(src, dst)
        u0, v0 = np.floor(dst.min(0) - 60).astype(int); u1, v1 = np.ceil(dst.max(0) + 60).astype(int)
        u0, v0 = max(u0, 0), max(v0, 0); u1, v1 = min(u1, self.mw), min(v1, self.mh)
        if u1 <= u0 or v1 <= v0:
            return
        A[:, 2] -= [u0, v0]
        roi = cv2.warpAffine(ipm, A, (u1 - u0, v1 - v0))
        msk = cv2.warpAffine(np.full(ipm.shape[:2], 255, np.uint8), A, (u1 - u0, v1 - v0)) > 0
        msk = cv2.erode(msk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.mosaico[v0:v1, u0:u1][msk] = roi[msk]
        self.cubierto[v0:v1, u0:u1][msk] = 255

    # ------------------------------------------------------------ al final
    def resultados(self):
        vistas = np.maximum(self.vistas, 1)[..., None]
        media = self.votos / vistas
        p_dano = 1 - media[..., 0]
        dano = ((p_dano >= PROB_MIN) & (self.vistas >= VISTAS_MIN)).astype(np.uint8)
        n, lab = cv2.connectedComponents(cv2.morphologyEx(dano, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
        det = []
        for i in range(1, n):
            celdas = np.argwhere(lab == i)
            if len(celdas) < 2:
                continue
            w = p_dano[lab == i]
            suma = self.votos[lab == i][:, 1:].sum(0)
            k = int(np.argmax(suma)) + 1
            yc = self.y0 + (np.average(celdas[:, 0], weights=w) + 0.5) * CELDA
            xc = self.x0 + (np.average(celdas[:, 1], weights=w) + 0.5) * CELDA
            d = {"id": len(det) + 1, "clase": C.CLASES[k], "confianza": round(float(media[lab == i][:, k].max()), 3),
                 "x": round(float(xc), 2), "y": round(float(yc), 2), "celdas": int(len(celdas)),
                 "caja": [round(self.x0 + celdas[:, 1].min() * CELDA, 2), round(self.x0 + (celdas[:, 1].max() + 1) * CELDA, 2),
                          round(self.y0 + celdas[:, 0].min() * CELDA, 2), round(self.y0 + (celdas[:, 0].max() + 1) * CELDA, 2)]}
            d.update(self._medir(d))
            det.append(d)
        return det

    def _medir(self, d):
        """Mide el daño con el pipeline OpenCV sobre su recorte del ortomosaico."""
        xa, xb, ya, yb = d["caja"]
        u0, u1 = int((xa - self.x0 - 0.2) * MOSAICO_PXM), int((xb - self.x0 + 0.2) * MOSAICO_PXM)
        v0, v1 = int((self.y1 - yb - 0.2) * MOSAICO_PXM), int((self.y1 - ya + 0.2) * MOSAICO_PXM)
        u0, v0 = max(u0, 0), max(v0, 0)
        rec = self.mosaico[v0:v1, u0:u1]; val = self.cubierto[v0:v1, u0:u1] > 0
        if rec.size == 0 or val.mean() < 0.3:
            return {}
        r = PO.procesar(rec, val, MOSAICO_PXM)
        if d["clase"] == "fisura":
            largo_px = max(1, cv2.countNonZero(PO.esqueleto(r["fisuras"])))
            ancho_mm = cv2.countNonZero(r["fisuras"]) / largo_px * 1000 / MOSAICO_PXM   # área / longitud
            return {"longitud_m": round(largo_px / MOSAICO_PXM, 2), "ancho_mm": round(ancho_mm, 1)}
        if d["clase"] == "bache":
            return {"area_m2": round(cv2.countNonZero(r["baches"]) / MOSAICO_PXM ** 2, 3)}
        m = cv2.morphologyEx(r["fisuras"], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        return {"area_m2": round(cv2.countNonZero(m) / MOSAICO_PXM ** 2, 3)}
