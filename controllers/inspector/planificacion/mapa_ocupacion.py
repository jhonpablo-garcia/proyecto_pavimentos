"""
Mapa de ocupación en grilla (0.1 m por celda) con tres capas:

  estatico   : obstáculos conocidos de antemano (sardineles, autos, postes)
  descubierto: obstáculos nuevos confirmados por el LiDAR (p. ej. conos de obra)
  dinamico   : celdas vistas ocupadas recientemente (personas en movimiento); se olvidan solas

Clasificación estático/dinámico por PERSISTENCIA: si una celda se ve ocupada de forma
continua durante PERSISTENCIA_ESTATICO segundos, el objeto no se mueve -> pasa a
"descubierto" y obliga a replanificar. Un peatón que camina no se queda en la misma celda.

Para planificar, los obstáculos se INFLAN con el radio del robot (espacio de configuración)
y se agrega un costo suave cerca de ellos para que la ruta no roce los objetos.
"""
import math
import numpy as np
import cv2
import config as C


class MapaOcupacion:
    def __init__(self):
        self.res = C.RESOLUCION
        self.x0, self.y0 = C.VIA_X[0], C.VIA_Y[0]
        self.nx = int(round((C.VIA_X[1] - C.VIA_X[0]) / self.res))
        self.ny = int(round((C.VIA_Y[1] - C.VIA_Y[0]) / self.res))
        self.estatico = np.zeros((self.ny, self.nx), np.uint8)       # [fila=y, col=x]
        self.descubierto = np.zeros_like(self.estatico)
        self.persistencia = np.zeros(self.estatico.shape, np.float32)
        self.ultimo_visto = np.full(self.estatico.shape, -1e9, np.float32)
        self._construir_estatico()
        self.actualizar_costos()

    # ------------------------------------------------------------ conversión mundo <-> celda
    def a_celda(self, x, y):
        return (int(np.clip((y - self.y0) / self.res, 0, self.ny - 1)),
                int(np.clip((x - self.x0) / self.res, 0, self.nx - 1)))

    def a_mundo(self, fila, col):
        return self.x0 + (col + 0.5) * self.res, self.y0 + (fila + 0.5) * self.res

    # ------------------------------------------------------------ mapa previo
    def _construir_estatico(self):
        e = self.estatico
        e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = 1                    # bordes del mapa
        for f in range(self.ny):                                         # veredas: fuera de la calzada
            _, y = self.a_mundo(f, 0)
            if abs(y) > C.MEDIO_ANCHO_CALZADA:
                e[f, :] = 1
        for (xa, xb, ya, yb) in C.AUTOS:
            fa, ca = self.a_celda(xa, ya); fb, cb = self.a_celda(xb, yb)
            e[fa:fb + 1, ca:cb + 1] = 1
        for (px, py) in C.POSTES:
            f, c = self.a_celda(px, py)
            cv2.circle(e, (c, f), max(1, int(round(C.RADIO_POSTE / self.res))), 1, -1)

    # ------------------------------------------------------------ espacio de configuración
    def actualizar_costos(self):
        self._version = getattr(self, "_version", 0) + 1
        ocup = ((self.estatico | self.descubierto) > 0).astype(np.uint8)
        dist = cv2.distanceTransform(1 - ocup, cv2.DIST_L2, 5) * self.res   # m al obstáculo más cercano
        self.dist = dist
        r_inf = C.RADIO_ROBOT + C.MARGEN_SEGURIDAD
        self.bloqueado = dist <= r_inf
        suave = np.clip((C.RADIO_COSTO_SUAVE - (dist - r_inf)) / C.RADIO_COSTO_SUAVE, 0, 1)
        self.costo = 1.0 + 4.0 * suave ** 2

    # ------------------------------------------------------------ actualización con LiDAR
    def integrar_lidar(self, pts_mundo, t, dt):
        """Marca celdas observadas; devuelve True si se confirmó un obstáculo NUEVO."""
        vistos = np.zeros(self.estatico.shape, bool)
        if len(pts_mundo):
            f = ((pts_mundo[:, 1] - self.y0) / self.res).astype(int)
            c = ((pts_mundo[:, 0] - self.x0) / self.res).astype(int)
            ok = (f >= 0) & (f < self.ny) & (c >= 0) & (c < self.nx)
            vistos[f[ok], c[ok]] = True
        # tolerancia de ±1 celda (ruido del LiDAR y de la pose)
        vistos_d = cv2.dilate(vistos.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        cerca_estatico = cv2.dilate(self.estatico, np.ones((5, 5), np.uint8)) > 0
        self.ultimo_visto[vistos] = t
        self.persistencia[vistos_d] += dt
        self.persistencia[~vistos_d] = 0.0
        nuevos = (self.persistencia >= C.PERSISTENCIA_ESTATICO) & vistos & ~cerca_estatico & (self.descubierto == 0)
        if nuevos.any():
            self.descubierto[nuevos] = 1
            self.actualizar_costos()
            return True
        return False

    def es_mapeado(self, pts_mundo, tol_celdas=2):
        """True para cada punto que cae sobre (o junto a) un obstáculo estático o descubierto."""
        if len(pts_mundo) == 0:
            return np.zeros(0, bool)
        if not hasattr(self, "_mapeado_d") or self._mapeado_ver != self._version:
            k = np.ones((2 * tol_celdas + 1,) * 2, np.uint8)
            self._mapeado_d = cv2.dilate(((self.estatico | self.descubierto) > 0).astype(np.uint8), k) > 0
            self._mapeado_ver = self._version
        f = np.clip(((pts_mundo[:, 1] - self.y0) / self.res).astype(int), 0, self.ny - 1)
        c = np.clip(((pts_mundo[:, 0] - self.x0) / self.res).astype(int), 0, self.nx - 1)
        return self._mapeado_d[f, c]

    def limpiar_descubiertos(self, t, antiguedad=4.0):
        """Olvida obstáculos descubiertos que no se ven hace `antiguedad` s (p. ej. un objeto
        que fue retirado). Se usa solo cuando no existe ruta."""
        viejos = (self.descubierto > 0) & ((t - self.ultimo_visto) > antiguedad)
        if viejos.any():
            self.descubierto[viejos] = 0
            self.actualizar_costos()
        return int(viejos.sum())

    def imagen(self, ruta=None, pose=None):
        """Imagen BGR del mapa (para depuración y para el informe)."""
        img = np.full(self.estatico.shape + (3,), 255, np.uint8)
        img[self.bloqueado] = (200, 200, 230)
        img[self.estatico > 0] = (90, 90, 90)
        img[self.descubierto > 0] = (0, 120, 255)
        if ruta:
            pts = np.array([[(x - self.x0) / self.res, (y - self.y0) / self.res] for x, y in ruta], np.int32)
            cv2.polylines(img, [pts], False, (200, 0, 0), 1)
        return img[::-1]

    def dinamico(self, t):
        """Celdas vistas hace menos de OLVIDO_DINAMICO s que no son estáticas (personas)."""
        return ((t - self.ultimo_visto) < C.OLVIDO_DINAMICO) & (self.estatico == 0) & (self.descubierto == 0)

    def ruta_bloqueada(self, ruta, desde=0, hasta=40):
        for (x, y) in ruta[desde:desde + hasta]:
            f, c = self.a_celda(x, y)
            if self.bloqueado[f, c]:
                return True
        return False
