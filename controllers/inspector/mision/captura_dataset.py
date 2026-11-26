"""
Captura automática del dataset de parches de pavimento (Etapa 3).

Mientras el robot hace la misión en el MUNDO DE ENTRENAMIENTO (otros daños que el de la misión
final), cada ~0.25 s se toma la imagen de la cámara de piso, se transforma a vista cenital y se
recortan parches de 0.5 m (paso 0.25 m). Cada parche se etiqueta automáticamente con la verdad de
terreno (ver vision/etiquetado.py) y se guarda en dataset/<clase>/.

Para no desbalancear el dataset solo se guarda una fracción de los parches "sano".
"""
import csv, os
import numpy as np
import cv2
import config as C
from vision.camara_ipm import CamaraPiso
from vision.etiquetado import Etiquetador
from vision import pipeline_opencv as PO

FRACCION_SANO = 0.07
CADA_N_PASOS = 8


class CapturaDataset:
    def __init__(self, carpeta):
        self.carpeta = carpeta
        for c in C.CLASES:
            os.makedirs(os.path.join(carpeta, c), exist_ok=True)
        os.makedirs(os.path.join(carpeta, "_vistas"), exist_ok=True)
        self.cam = CamaraPiso()
        self.etq = Etiquetador(C.ARCHIVO_DANOS_VERDAD, C.CARPETA_TEXTURAS_DANOS)
        self.rng = np.random.default_rng(5)
        self.f = open(os.path.join(carpeta, "etiquetas.csv"), "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["archivo", "clase", "fraccion", "id_dano", "x_centro", "y_centro", "t"])
        self.n = {c: 0 for c in C.CLASES}; self.k = 0; self.figs = 0
        lado = int(C.PARCHE_M * C.IPM_PXM)
        g = (np.arange(10) + 0.5) / 10 * lado
        self.muestras = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)      # (col, fila) dentro del parche

    def paso(self, t, k, sen, pose_real):
        if k % CADA_N_PASOS:
            return
        img = sen.imagen_piso()
        if img is None:
            return
        ipm = self.cam.ipm(img); self.k += 1
        for (f0, c0, lado) in self.cam.parches(0.25):
            pts = np.array([self.cam.robot_a_mundo(*self.cam.ipm_a_robot(f0 + fr, c0 + co), pose_real)
                            for co, fr in self.muestras])
            e = self.etq.etiquetar(pts)
            if e is None:
                continue
            clase, frac, idd = e
            if clase == "sano" and self.rng.random() > FRACCION_SANO:
                continue
            nombre = f"{clase}/{C.NOMBRE_MUNDO}_{self.k:05d}_{f0:03d}_{c0:03d}.png"
            cv2.imwrite(os.path.join(self.carpeta, nombre), ipm[f0:f0 + lado, c0:c0 + lado])
            xc, yc = pts.mean(0)
            self.w.writerow([nombre, clase, round(frac, 4), idd, round(xc, 2), round(yc, 2), round(t, 2)])
            self.n[clase] += 1
        # algunas vistas completas con el pipeline OpenCV, para el informe
        if self.k % 40 == 0 and self.figs < 25:
            res = PO.procesar(ipm, self.cam.mascara_valida, C.IPM_PXM)
            cv2.imwrite(os.path.join(self.carpeta, "_vistas", f"vista_{self.k:05d}.jpg"),
                        np.vstack([cv2.resize(img, (self.cam.ipm_w * 4 // 1, int(img.shape[0] * self.cam.ipm_w * 4 / img.shape[1]))),
                                   PO.figura(ipm, res)]))
            self.figs += 1

    def cerrar(self):
        self.f.close()
        print(f"[dataset] parches guardados: {self.n}")
