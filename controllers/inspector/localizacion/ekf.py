"""
Filtro de Kalman Extendido (EKF) para localizar el robot en el plano.

Estado:  x = [x, y, θ]ᵀ          Covarianza: P (3x3)

PREDICCIÓN (odometría de encoders, entrada u = [Δs, Δθ]):
    x⁻ = f(x, u) = [x + Δs cos(θ + Δθ/2),  y + Δs sin(θ + Δθ/2),  θ + Δθ]
    F  = ∂f/∂x = [[1, 0, −Δs sin(θ+Δθ/2)],
                  [0, 1,  Δs cos(θ+Δθ/2)],
                  [0, 0,  1             ]]
    V  = ∂f/∂u (2 entradas)          Q = V·M·Vᵀ,  M = diag(σs², σθ²) proporcional al movimiento
    P⁻ = F P Fᵀ + Q

CORRECCIÓN 1 — IMU (orientación absoluta):
    z = θ_imu,   h(x) = θ,   H = [0, 0, 1],   R = σ_imu²

CORRECCIÓN 2 — LiDAR a postes de posición conocida (xₗ, yₗ):
    z = [r, φ]  (rango y rumbo medidos)
    h(x) = [ √(dx² + dy²),  atan2(dy, dx) − θ ],   dx = xₗ − x,  dy = yₗ − y
    H = [[−dx/r, −dy/r,  0],
         [ dy/r², −dx/r², −1]]
En ambos casos:  K = P⁻Hᵀ(HP⁻Hᵀ + R)⁻¹,   x = x⁻ + K(z − h(x⁻)),   P = (I − KH)P⁻
"""
import math
import numpy as np


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class EKF:
    def __init__(self, pose0, sigma0=(0.05, 0.05, 0.02)):
        self.x = np.array(pose0, dtype=float)
        self.P = np.diag(np.square(sigma0))
        self.n_correcciones = 0

    # ------------------------------------------------------------ predicción
    def predecir(self, ds, dth, k_s=0.03, k_th=0.03, base=1e-4):
        x, y, th = self.x
        a = th + dth / 2
        self.x = np.array([x + ds * math.cos(a), y + ds * math.sin(a), _ang(th + dth)])
        F = np.array([[1, 0, -ds * math.sin(a)], [0, 1, ds * math.cos(a)], [0, 0, 1]])
        V = np.array([[math.cos(a), -0.5 * ds * math.sin(a)],
                      [math.sin(a), 0.5 * ds * math.cos(a)],
                      [0, 1]])
        M = np.diag([(k_s * abs(ds) + base) ** 2, (k_th * abs(dth) + 0.02 * abs(ds) + base) ** 2])
        self.P = F @ self.P @ F.T + V @ M @ V.T

    # ------------------------------------------------------------ corrección genérica
    def _corregir(self, innov, H, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[2] = _ang(self.x[2])
        I = np.eye(3)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T   # forma de Joseph (estable)
        self.n_correcciones += 1
        return float(innov @ np.linalg.inv(S) @ innov)                  # distancia de Mahalanobis²

    def corregir_imu(self, theta_medido, sigma):
        H = np.array([[0.0, 0.0, 1.0]])
        innov = np.array([_ang(theta_medido - self.x[2])])
        return self._corregir(innov, H, np.array([[sigma ** 2]]))

    def corregir_poste(self, r_med, phi_med, poste, sig_r, sig_phi, gate_chi2=9.21):
        dx, dy = poste[0] - self.x[0], poste[1] - self.x[1]
        q = dx * dx + dy * dy; r = math.sqrt(q)
        h = np.array([r, _ang(math.atan2(dy, dx) - self.x[2])])
        H = np.array([[-dx / r, -dy / r, 0.0], [dy / q, -dx / q, -1.0]])
        innov = np.array([r_med - h[0], _ang(phi_med - h[1])])
        R = np.diag([sig_r ** 2, sig_phi ** 2])
        S = H @ self.P @ H.T + R
        if innov @ np.linalg.inv(S) @ innov > gate_chi2:       # rechazo de valores atípicos (99 %)
            return False
        self._corregir(innov, H, R)
        return True

    @property
    def pose(self):
        return tuple(self.x)
