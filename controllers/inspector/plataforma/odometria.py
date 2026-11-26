"""
Odometría por encoders con un modelo de imperfecciones de rueda real.

El robot "cree" que sus ruedas tienen el radio nominal (0.0975 m), pero se agrega:
  - ruido gaussiano proporcional al giro de cada rueda (RUIDO_ENCODER)
  - error de calibración: la rueda derecha recorre un poco más de lo que se cree
Así la odometría se desvía con el tiempo, como en un robot físico, y el EKF debe corregirla.
"""
import numpy as np
import config as C
from plataforma.base_diferencial import incremento_odometria, integrar


class Odometria:
    def __init__(self, phi_l0, phi_r0, pose0, semilla=1):
        self.phi_l, self.phi_r = phi_l0, phi_r0
        self.x, self.y, self.th = pose0
        self.rng = np.random.default_rng(semilla)

    def actualizar(self, phi_l, phi_r):
        dl, dr = phi_l - self.phi_l, phi_r - self.phi_r
        self.phi_l, self.phi_r = phi_l, phi_r
        # lo que "miden" los encoders imperfectos
        dl_m = dl * (1 + C.RUIDO_ENCODER * self.rng.standard_normal())
        dr_m = dr * (1 + C.RUIDO_ENCODER * self.rng.standard_normal()) * (1 - C.ERROR_CALIB_RUEDA_DER)
        ds, dth = incremento_odometria(dl_m, dr_m)
        self.x, self.y, self.th = integrar(self.x, self.y, self.th, ds, dth)
        return ds, dth
