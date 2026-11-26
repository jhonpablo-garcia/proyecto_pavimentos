"""
Capa de percepción: habilita y lee todos los sensores del robot.

Sensores usados para navegar:   encoders de rueda, IMU (InertialUnit + giroscopio), LiDAR 2D,
                                cámara de piso (inspección), cámara frontal (seguridad).
Sensor de referencia:           GPS -> SOLO verdad de terreno (medir error), nunca para navegar.
"""
import numpy as np


class Sensores:
    def __init__(self, robot, dt_ms, camaras=True):
        self.robot = robot
        g = robot.getDevice
        self.enc_izq = g("left wheel sensor"); self.enc_der = g("right wheel sensor")
        self.imu = g("imu"); self.gyro = g("giroscopio")
        self.lidar = g("lidar")
        self.cam_piso = g("camara_piso"); self.cam_frontal = g("camara_frontal")
        self.gps = g("gps")
        for s in (self.enc_izq, self.enc_der, self.imu, self.gyro, self.gps):
            s.enable(dt_ms)
        self.lidar.enable(dt_ms)
        if camaras:
            self.cam_piso.enable(2 * dt_ms)        # 15.6 Hz es suficiente para inspección
            self.cam_frontal.enable(4 * dt_ms)     # 7.8 Hz para seguridad
        # sonares del Pioneer (ultrasónicos): disponibles como respaldo
        self.sonares = []
        for i in range(16):
            s = g(f"so{i}"); s.enable(dt_ms); self.sonares.append(s)
        n = self.lidar.getHorizontalResolution()
        fov = self.lidar.getFov()
        # Webots: el primer rayo apunta a +fov/2 (izquierda) y barre hacia la derecha
        self.angulos_lidar = fov / 2 - np.arange(n) * fov / n

    # --- lecturas -------------------------------------------------------------
    def encoders(self):
        return self.enc_izq.getValue(), self.enc_der.getValue()

    def yaw_imu(self):
        return self.imu.getRollPitchYaw()[2]

    def velocidad_angular(self):
        return self.gyro.getValues()[2]

    def lidar_rangos(self):
        """Devuelve (rangos[m], angulos[rad]) en el marco del robot; inf = sin retorno."""
        r = np.array(self.lidar.getRangeImage(), dtype=float)
        r[(r < self.lidar.getMinRange()) | (r >= self.lidar.getMaxRange())] = np.inf
        return r, self.angulos_lidar

    @staticmethod
    def _imagen(cam):
        buf = cam.getImage()
        if buf is None:
            return None
        return np.frombuffer(buf, np.uint8).reshape(cam.getHeight(), cam.getWidth(), 4)[:, :, :3].copy()

    def imagen_piso(self):
        return self._imagen(self.cam_piso)

    def imagen_frontal(self):
        return self._imagen(self.cam_frontal)

    def gps_verdad(self):
        """Posición real (x, y). Uso exclusivo para evaluación."""
        v = self.gps.getValues()
        return v[0], v[1]
