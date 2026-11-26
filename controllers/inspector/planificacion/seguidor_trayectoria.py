"""
Seguidor de trayectoria Pure Pursuit para robot diferencial.

Se busca el punto de la ruta a una distancia de anticipación L_d delante del robot y se
calcula la curvatura del arco que lo une con el robot:
    α = ángulo al punto objetivo en el marco del robot
    κ = 2·sin(α) / L_d          ω = v·κ
Si el punto objetivo queda muy de lado (|α| grande), el robot primero gira en el sitio.
La velocidad se reduce en curvas y al acercarse a la meta.
"""
import math
import config as C


class PurePursuit:
    def __init__(self):
        self.ruta, self.idx = [], 0
        self.girando = 0          # sentido del giro en el sitio (histéresis para no oscilar)

    def nueva_ruta(self, puntos):
        self.ruta, self.idx, self.girando = list(puntos), 0, 0

    def comando(self, pose, v_max=None):
        v_max = v_max or C.V_CRUCERO
        x, y, th = pose
        if not self.ruta:
            return 0.0, 0.0, True
        # avanzar el índice al punto más cercano (sin retroceder)
        best, dmin = self.idx, float("inf")
        for i in range(self.idx, min(self.idx + 60, len(self.ruta))):
            d = math.hypot(self.ruta[i][0] - x, self.ruta[i][1] - y)
            if d < dmin:
                best, dmin = i, d
        self.idx = best
        gx, gy = self.ruta[-1]
        d_meta = math.hypot(gx - x, gy - y)
        if d_meta < C.TOL_LLEGADA:
            return 0.0, 0.0, True
        # punto de anticipación
        objetivo = self.ruta[-1]
        for i in range(self.idx, len(self.ruta)):
            if math.hypot(self.ruta[i][0] - x, self.ruta[i][1] - y) >= C.LOOKAHEAD:
                objetivo = self.ruta[i]; break
        alfa = math.atan2(objetivo[1] - y, objetivo[0] - x) - th
        alfa = (alfa + math.pi) % (2 * math.pi) - math.pi
        if abs(alfa) > 0.9 or (self.girando and abs(alfa) > 0.35):   # girar en el sitio
            if not self.girando:
                self.girando = 1 if alfa > 0 else -1
            return 0.0, 0.7 * self.girando, False
        self.girando = 0
        v = v_max * max(0.35, 1 - abs(alfa) / 1.2) * min(1.0, 0.5 + d_meta)
        w = max(-C.W_MAX, min(C.W_MAX, 2 * v * math.sin(alfa) / C.LOOKAHEAD))
        return v, w, False

    def restante(self):
        return self.ruta[self.idx:]
