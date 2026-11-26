"""
Máquina de estados de la misión de inspección.

    PLANIFICAR ──► NAVEGAR ──► (llegó al punto) ──► PLANIFICAR siguiente ... ──► FIN
                     │  ▲
     obstáculo en    │  │ pasillo libre
     el pasillo      ▼  │
                   ESPERAR ── espera > ESPERA_MAX ──► PLANIFICAR (rodear)
                     
    NAVEGAR ── obstáculo nuevo confirmado sobre la ruta ──► PLANIFICAR (replanificación)
"""
import math
import numpy as np
import cv2
import config as C
from planificacion.astar import astar, suavizar, densificar
from planificacion.seguidor_trayectoria import PurePursuit


class Mision:
    def __init__(self, mapa, registro):
        self.mapa, self.reg = mapa, registro
        self.puntos = list(C.RUTA_INSPECCION)
        self.k = 0
        self.estado = "PLANIFICAR"
        self.pp = PurePursuit()
        self.t_espera = 0.0; self.t_libre = 0.0
        self.replanificaciones = 0; self.esperas = 0
        self.distancia = 0.0

    def _planificar(self, pose, t, motivo, extra=None):
        if motivo != "nuevo_destino":
            print(f"[mision] t={t:6.1f}s replanificación ({motivo}) en ({pose[0]:.1f}, {pose[1]:.1f})")
        inicio = self.mapa.a_celda(pose[0], pose[1])
        meta = self.mapa.a_celda(*self.puntos[self.k])
        celdas = astar(self.mapa.bloqueado, self.mapa.costo, inicio, meta, extra)
        if celdas is None:
            self.reg.evento(t, "sin_ruta", destino=self.puntos[self.k])
            return False
        celdas = suavizar(self.mapa.bloqueado if extra is None else self.mapa.bloqueado | extra, celdas)
        pts = densificar([self.mapa.a_mundo(f, c) for f, c in celdas])
        self.pp.nueva_ruta(pts)
        self.reg.ruta(t, pts)
        self.reg.evento(t, "plan", motivo=motivo, destino=self.puntos[self.k], largo_m=round(_largo(pts), 2))
        if motivo != "nuevo_destino":
            self.replanificaciones += 1
        return True

    def paso(self, t, dt, pose, obst_pasillo, mapa_cambio):
        """Devuelve (v, ω) para este paso de control."""
        if self.estado == "FIN":
            return 0.0, 0.0
        if self.estado == "PLANIFICAR":
            motivo = getattr(self, "_motivo", "nuevo_destino")
            extra = None
            if motivo == "rodear_obstaculo":      # tratar lo que bloquea el pasillo como ocupado
                r = int((C.RADIO_ROBOT + C.MARGEN_SEGURIDAD) / C.RESOLUCION)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                extra = cv2.dilate(self.mapa.dinamico(t).astype(np.uint8), k) > 0
            if self._planificar(pose, t, motivo, extra):
                self.estado = "NAVEGAR"; self.fallos = 0
            else:
                self.fallos = getattr(self, "fallos", 0) + 1
                if self.fallos == 1:
                    n = self.mapa.limpiar_descubiertos(t)
                    self.reg.evento(t, "limpieza_mapa", celdas=n)
                elif self.fallos >= 3:                       # punto inalcanzable: se omite
                    self.reg.evento(t, "punto_omitido", indice=self.k)
                    print(f"[mision] t={t:6.1f}s punto {self.k} inalcanzable: se omite")
                    self.k += 1; self.fallos = 0
                    if self.k >= len(self.puntos):
                        self.estado = "FIN"
                return 0.0, 0.0
            self._motivo = "nuevo_destino"
            return 0.0, 0.0

        if self.estado == "ESPERAR":
            self.t_espera += dt
            if mapa_cambio:
                self.reg.evento(t, "obstaculo_nuevo", pose=[round(p, 2) for p in pose[:2]])
                self.estado, self._motivo = "PLANIFICAR", "obstaculo_nuevo"
                return 0.0, 0.0
            self.t_libre = self.t_libre + dt if not obst_pasillo else 0.0
            if self.t_libre > 0.6:
                self.reg.evento(t, "reanuda", espera_s=round(self.t_espera, 1))
                self.estado = "NAVEGAR"
            elif self.t_espera > C.ESPERA_MAX:
                self.reg.evento(t, "rodear", espera_s=round(self.t_espera, 1))
                self.estado, self._motivo = "PLANIFICAR", "rodear_obstaculo"
            return 0.0, 0.0

        # NAVEGAR
        if mapa_cambio and self.mapa.ruta_bloqueada(self.pp.restante()):
            self.reg.evento(t, "obstaculo_nuevo", pose=[round(p, 2) for p in pose[:2]])
            self.estado, self._motivo = "PLANIFICAR", "obstaculo_nuevo"
            return 0.0, 0.0
        if obst_pasillo:
            self.esperas += 1; self.t_espera = 0.0; self.t_libre = 0.0
            self.reg.evento(t, "espera", pose=[round(p, 2) for p in pose[:2]])
            self.estado = "ESPERAR"
            return 0.0, 0.0
        v, w, llego = self.pp.comando(pose)
        if llego:
            self.reg.evento(t, "punto_alcanzado", indice=self.k, punto=self.puntos[self.k])
            self.k += 1
            if self.k >= len(self.puntos):
                self.estado = "FIN"; self.reg.evento(t, "fin")
                return 0.0, 0.0
            self.estado = "PLANIFICAR"
            return 0.0, 0.0
        self.distancia += abs(v) * dt
        return v, w


def _largo(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
