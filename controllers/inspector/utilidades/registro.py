"""Registro de la misión en CSV (una fila por paso) y JSON (eventos y rutas)."""
import csv, json, os


class Registro:
    def __init__(self, carpeta, nombre, columnas):
        os.makedirs(carpeta, exist_ok=True)
        self.carpeta = carpeta
        self.f = open(os.path.join(carpeta, nombre), "w", newline="")
        self.w = csv.writer(self.f); self.w.writerow(columnas)
        self.eventos, self.rutas = [], []

    def fila(self, valores):
        self.w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in valores])

    def evento(self, t, tipo, **datos):
        self.eventos.append({"t": round(t, 2), "tipo": tipo, **datos})

    def ruta(self, t, puntos):
        self.rutas.append({"t": round(t, 2), "puntos": [[round(x, 2), round(y, 2)] for x, y in puntos]})

    def cerrar(self, extra=None):
        self.f.close()
        with open(os.path.join(self.carpeta, "eventos.json"), "w", encoding="utf-8") as g:
            json.dump({"eventos": self.eventos, "rutas": self.rutas, **(extra or {})}, g, ensure_ascii=False)
