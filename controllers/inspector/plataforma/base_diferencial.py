"""
Modelo cinemático del robot diferencial Pioneer 3-DX.

Parámetros (Pioneer3dx.proto, Webots R2025a):
    r = 0.0975 m   radio de rueda
    L = 0.33 m     distancia entre ruedas (anclajes en y = ±0.165 m)

Cinemática directa (velocidades de rueda -> velocidad del robot):
    v = r (ωR + ωL) / 2
    ω = r (ωR − ωL) / L

Cinemática inversa (velocidad deseada -> velocidades de rueda):
    ωR = (v + ω L/2) / r
    ωL = (v − ω L/2) / r

Odometría (integración discreta con los incrementos de los encoders ΔφL, ΔφR):
    Δs = r (ΔφR + ΔφL) / 2      Δθ = r (ΔφR − ΔφL) / L
    x += Δs cos(θ + Δθ/2)       y += Δs sin(θ + Δθ/2)      θ += Δθ
"""
import math

RADIO_RUEDA = 0.0975
DIST_RUEDAS = 0.33
W_MAX_RUEDA = 12.3          # rad/s (límite del motor del Pioneer 3-DX en Webots)


class BaseDiferencial:
    def __init__(self, robot):
        self.izq = robot.getDevice("left wheel")
        self.der = robot.getDevice("right wheel")
        for m in (self.izq, self.der):
            m.setPosition(float("inf"))      # control por velocidad
            m.setVelocity(0.0)

    @staticmethod
    def inversa(v, w):
        wr = (v + w * DIST_RUEDAS / 2) / RADIO_RUEDA
        wl = (v - w * DIST_RUEDAS / 2) / RADIO_RUEDA
        k = max(1.0, abs(wr) / W_MAX_RUEDA, abs(wl) / W_MAX_RUEDA)   # saturación conservando la curvatura
        return wl / k, wr / k

    @staticmethod
    def directa(wl, wr):
        return RADIO_RUEDA * (wr + wl) / 2, RADIO_RUEDA * (wr - wl) / DIST_RUEDAS

    def mover(self, v, w):
        wl, wr = self.inversa(v, w)
        self.izq.setVelocity(wl)
        self.der.setVelocity(wr)
        return wl, wr

    def detener(self):
        self.izq.setVelocity(0.0)
        self.der.setVelocity(0.0)


def incremento_odometria(d_phi_l, d_phi_r):
    """Devuelve (Δs, Δθ) a partir de los incrementos de ángulo de las ruedas [rad]."""
    ds = RADIO_RUEDA * (d_phi_r + d_phi_l) / 2
    dth = RADIO_RUEDA * (d_phi_r - d_phi_l) / DIST_RUEDAS
    return ds, dth


def integrar(x, y, th, ds, dth):
    xm = th + dth / 2
    return x + ds * math.cos(xm), y + ds * math.sin(xm), normalizar(th + dth)


def normalizar(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
