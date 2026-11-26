"""
Clasificador de daños con la CNN entrenada (PavNet) ejecutada en ONNX Runtime (solo CPU).

Entrada: lista de parches BGR de 0.5 m  ->  Salida: probabilidades por clase (softmax).
No necesita PyTorch: el modelo se exportó a ONNX, formato estándar y liviano.
"""
import os
import numpy as np
import cv2
import onnxruntime as ort
import config as C

TAM = 96


class ClasificadorCNN:
    def __init__(self, ruta=None):
        ruta = ruta or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modelos", "cnn_pavimento.onnx")
        op = ort.SessionOptions(); op.intra_op_num_threads = 2
        self.sesion = ort.InferenceSession(ruta, op, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name

    def predecir(self, parches):
        if not parches:
            return np.zeros((0, len(C.CLASES)), np.float32)
        x = np.stack([cv2.resize(p, (TAM, TAM), interpolation=cv2.INTER_AREA) for p in parches]).astype(np.float32)
        x = ((x / 255.0) - 0.5) / 0.25
        logits = self.sesion.run(None, {self.entrada: x.transpose(0, 3, 1, 2)})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
