"""
Detección de personas con YOLOv8n (preentrenado en COCO, clase 0 = "person") en ONNX Runtime.

YOLO divide la imagen en una rejilla y, en una sola pasada de la red, predice cajas
(cx, cy, w, h) y la probabilidad de 80 clases para cada una. Se filtran las cajas de "person"
con confianza ≥ YOLO_CONF y se eliminan duplicados con supresión de no-máximos (NMS).

POSICIÓN de la persona: el borde inferior de la caja (los pies) toca el suelo; intersectando el
rayo de ese píxel con el plano del suelo (geometría de la cámara frontal) se obtiene la distancia
y el desplazamiento lateral respecto al robot.
"""
import math, os, time
import numpy as np
import cv2
import onnxruntime as ort
import config as C


class DetectorPersonas:
    def __init__(self, ruta=None, tam=320):
        ruta = ruta or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modelos", "yolov8n_personas.onnx")
        op = ort.SessionOptions(); op.intra_op_num_threads = 2
        self.s = ort.InferenceSession(ruta, op, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name; self.tam = tam
        p = C.CAM_FRONTAL
        self.f = (p["ancho"] / 2) / math.tan(p["fov"] / 2)
        self.cx, self.cy = (p["ancho"] - 1) / 2, (p["alto"] - 1) / 2
        th = p["pitch"]
        self.R = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        self.Cpos = np.array([p["x"], 0.0, p["z"]])
        self.ms = []

    def _a_suelo(self, u, v):
        d = self.R @ np.array([1.0, -(u - self.cx) / self.f, -(v - self.cy) / self.f])
        if d[2] >= -1e-3:
            return None
        t = -self.Cpos[2] / d[2]
        return self.Cpos[0] + t * d[0], t * d[1]

    def detectar(self, bgr):
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        esc = self.tam / max(h, w)
        nh, nw = int(round(h * esc)), int(round(w * esc))
        lienzo = np.full((self.tam, self.tam, 3), 114, np.uint8)
        dy, dx = (self.tam - nh) // 2, (self.tam - nw) // 2
        lienzo[dy:dy + nh, dx:dx + nw] = cv2.resize(bgr, (nw, nh))
        x = cv2.cvtColor(lienzo, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.s.run(None, {self.inp: x})[0][0]          # (84, N)
        conf = out[4]                                         # clase 0 = persona
        idx = np.where(conf >= C.YOLO_CONF)[0]
        cajas, confs = [], []
        for i in idx:
            cx, cy, bw, bh = out[:4, i]
            x0 = (cx - bw / 2 - dx) / esc; y0 = (cy - bh / 2 - dy) / esc
            cajas.append([float(x0), float(y0), float(bw / esc), float(bh / esc)]); confs.append(float(conf[i]))
        det = []
        for k in np.array(cv2.dnn.NMSBoxes(cajas, confs, C.YOLO_CONF, 0.45)).reshape(-1):
            x0, y0, bw, bh = cajas[k]
            pie = self._a_suelo(x0 + bw / 2, min(h - 1, y0 + bh))
            det.append({"clase": "persona", "confianza": round(confs[k], 3),
                        "caja": [round(x0), round(y0), round(bw), round(bh)],
                        "x_rel": None if pie is None else round(pie[0], 2),
                        "y_rel": None if pie is None else round(pie[1], 2)})
        self.ms.append((time.perf_counter() - t0) * 1000)
        return det

    def validar(self, d, pts_lidar_robot):
        """Una 'persona' solo se acepta si (1) su tamaño en la imagen es coherente con una
        persona real a esa distancia y (2) el LiDAR ve un objeto 3D en esa posición.
        Así una fisura o mancha en el asfalto (plana) no puede detener al robot."""
        if d["x_rel"] is None:
            d["confirmada"] = False; d["motivo"] = "sin_distancia"; return d
        x, y, w, h = d["caja"]
        dist_cam = max(0.3, d["x_rel"] - C.CAM_FRONTAL["x"])
        alto_esperado = self.f * C.ALTURA_PERSONA / dist_cam
        geometria_ok = h >= C.ALTURA_MIN_FRACCION * alto_esperado and h >= 1.2 * w
        lidar_ok = False
        if len(pts_lidar_robot):
            dd = np.hypot(pts_lidar_robot[:, 0] - d["x_rel"], pts_lidar_robot[:, 1] - d["y_rel"])
            lidar_ok = bool((dd < C.LIDAR_CONFIRMA_RADIO).any())
        d["confirmada"] = bool(geometria_ok and lidar_ok)
        d["motivo"] = "ok" if d["confirmada"] else ("geometria" if not geometria_ok else "sin_lidar")
        return d

    @staticmethod
    def dibujar(bgr, det):
        img = bgr.copy()
        for d in det:
            x, y, w, h = d["caja"]
            ok = d.get("confirmada", True)
            col = (0, 0, 255) if ok else (0, 200, 255)          # rojo = persona confirmada, amarillo = descartada
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
            txt = f"persona {d['confianza']:.2f}" + (f" {d['x_rel']:.1f} m" if d["x_rel"] is not None else "")
            if not ok:
                txt += f" (descartada: {d.get('motivo')})"
            cv2.putText(img, txt, (x, max(12, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        return img
