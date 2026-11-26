"""
Gráficas y métricas de la misión de navegación (Etapa 2).

  1. Vista en planta de la avenida: trayectoria real (GPS), estimada (EKF) y solo odometría,
     rutas planificadas por A*, obstáculos conocidos y descubiertos.
  2. Error de localización en el tiempo: EKF vs odometría, con la banda ±3σ del EKF.

Uso:   python herramientas/graficar_navegacion.py
Salida: controllers/inspector/salidas/navegacion/{navegacion_planta.png, navegacion_error.png, metricas.json}
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(RAIZ, "controllers", "inspector", "salidas", "navegacion")
M = json.load(open(os.path.join(RAIZ, "datos", "mundo.json"), encoding="utf-8"))
d = pd.read_csv(os.path.join(S, "navegacion.csv"))
ev = json.load(open(os.path.join(S, "eventos.json"), encoding="utf-8")) if os.path.exists(os.path.join(S, "eventos.json")) else {"eventos": [], "rutas": []}

e_ekf = np.hypot(d.x_ekf - d.x_gps, d.y_ekf - d.y_gps)
e_odo = np.hypot(d.x_odo - d.x_gps, d.y_odo - d.y_gps)
dist = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d.x_gps), np.diff(d.y_gps)))])
met = {
    "tiempo_mision_s": float(d.t.iloc[-1]),
    "distancia_recorrida_m": round(float(dist[-1]), 1),
    "rmse_ekf_cm": round(float(np.sqrt(np.mean(e_ekf ** 2)) * 100), 2),
    "max_ekf_cm": round(float(e_ekf.max() * 100), 2),
    "rmse_odometria_cm": round(float(np.sqrt(np.mean(e_odo ** 2)) * 100), 1),
    "error_final_odometria_m": round(float(e_odo.iloc[-1]), 2),
    "deriva_odometria_pct_distancia": round(float(e_odo.iloc[-1] / dist[-1] * 100), 2),
    "replanificaciones": ev.get("replanificaciones"),
    "esperas_por_obstaculo": ev.get("esperas"),
    "ms_ciclo_promedio": round(float(d.ms_ciclo.mean()), 2),
    "ms_ciclo_p95": round(float(d.ms_ciclo.quantile(0.95)), 2),
}
json.dump(met, open(os.path.join(S, "metricas.json"), "w"), indent=2)
for k, v in met.items():
    print(f"{k:32s} {v}")

# ------------------------------------------------------------ 1. planta
fig, ax = plt.subplots(figsize=(16, 3.6))
x0, x1, a = M["x_min"], M["x_max"], M["ancho_calzada"] / 2
ax.add_patch(Rectangle((x0, -a), x1 - x0, 2 * a, color="0.35", zorder=0))
for s in (1, -1):
    ax.add_patch(Rectangle((x0, s * a if s > 0 else -a - 2.5), x1 - x0, 2.5, color="0.75", zorder=0))
ax.plot([x0, x1], [0, 0], "--", color="gold", lw=1, zorder=1)
for xa, xb, ya, yb in M["autos"]:
    ax.add_patch(Rectangle((xa, ya), xb - xa, yb - ya, color="tab:red", alpha=0.8, zorder=2))
for px, py in M["postes"]:
    ax.add_patch(Circle((px, py), 0.25, color="k", zorder=3))
for i, r in enumerate(ev.get("rutas", [])):
    p = np.array(r["puntos"])
    ax.plot(p[:, 0], p[:, 1], color="deepskyblue", lw=0.8, alpha=0.6, zorder=3, label="rutas A*" if i == 0 else None)
if ev.get("descubierto"):
    c = np.array(ev["descubierto"]) * 0.1
    ax.scatter(c[:, 1] + x0 - 1.0 + 0.05, c[:, 0] - 4.6 + 0.05, s=3, c="orange", zorder=4, label="obstáculos descubiertos (LiDAR)")
ax.plot(d.x_odo, d.y_odo, color="magenta", lw=1, alpha=0.7, zorder=4, label="solo odometría")
ax.plot(d.x_gps, d.y_gps, color="lime", lw=3, zorder=5, label="real (GPS)")
ax.plot(d.x_ekf, d.y_ekf, "--", color="k", lw=1.2, zorder=6, label="EKF")
ax.set_xlim(x0 - 1, x1 + 1); ax.set_ylim(-6.5, 6.5); ax.set_aspect("equal")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, 1.25))
fig.tight_layout(); fig.savefig(os.path.join(S, "navegacion_planta.png"), dpi=150)

# ------------------------------------------------------------ 2. error
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].plot(d.t, e_ekf * 100, color="k", lw=1, label=f"EKF (RMSE {met['rmse_ekf_cm']} cm)")
ax[0].fill_between(d.t, 0, 3 * np.hypot(d.sx, d.sy) * 100, color="tab:blue", alpha=0.2, label="±3σ EKF")
ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("error de posición (cm)"); ax[0].legend(fontsize=8); ax[0].set_title("Error del EKF")
ax[1].plot(d.t, e_odo, color="magenta", label="solo odometría")
ax[1].plot(d.t, e_ekf, color="k", label="EKF")
ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("error de posición (m)"); ax[1].legend(fontsize=8)
ax[1].set_title("EKF frente a odometría pura")
fig.tight_layout(); fig.savefig(os.path.join(S, "navegacion_error.png"), dpi=150)
print("Gráficas guardadas en", S)
