"""
Curvas de VALOR DEDUCIDO (VD) y de VALOR DEDUCIDO CORREGIDO (VDC) para pavimentos asfálticos
(ASTM D6433, Apéndice X3: fallas 1, 10 y 13; Fig. X3.20: curvas de corrección).

IMPORTANTE: la norma ASTM D6433 presenta estas relaciones SOLO como gráficas. Los puntos de abajo
son una DIGITALIZACIÓN APROXIMADA de esas curvas (densidad en escala logarítmica), suficiente para
fines académicos. Para un estudio profesional deben verificarse con las curvas originales de la
norma; basta con editar las tablas de este archivo.

Formato de cada curva: lista de (densidad %, valor deducido). Entre puntos se interpola de forma
lineal en log10(densidad).
"""
import math

# ---------------------------------------------------------------- valores deducidos
VD = {
    # 1. Piel de cocodrilo (m²)
    ("piel_cocodrilo", "L"): [(0.1, 4), (0.3, 8), (1, 14), (3, 23), (10, 37), (30, 50), (100, 62)],
    ("piel_cocodrilo", "M"): [(0.1, 8), (0.3, 14), (1, 22), (3, 33), (10, 50), (30, 64), (100, 78)],
    ("piel_cocodrilo", "H"): [(0.1, 12), (0.3, 19), (1, 29), (3, 42), (10, 60), (30, 76), (100, 91)],
    # 10. Fisuras longitudinales y transversales (m lineales)
    ("fisura", "L"): [(0.1, 0), (0.3, 1), (1, 3), (3, 7), (10, 14), (30, 23), (100, 33)],
    ("fisura", "M"): [(0.1, 2), (0.3, 4), (1, 8), (3, 14), (10, 26), (30, 40), (100, 56)],
    ("fisura", "H"): [(0.1, 4), (0.3, 8), (1, 15), (3, 25), (10, 42), (30, 60), (100, 80)],
    # 13. Baches (número de baches; densidad = n / área × 100)
    ("bache", "L"): [(0.01, 1), (0.03, 3), (0.1, 9), (0.3, 18), (1, 35), (3, 56), (10, 82)],
    ("bache", "M"): [(0.01, 3), (0.03, 7), (0.1, 15), (0.3, 30), (1, 54), (3, 78), (10, 98)],
    ("bache", "H"): [(0.01, 5), (0.03, 11), (0.1, 23), (0.3, 43), (1, 73), (3, 95), (10, 100)],
}

# ---------------------------------------------------------------- valores deducidos corregidos
# VDC en función del valor deducido total (VDT) y de q (número de VD mayores que 2,0)
VDC = {
    1: [(0, 0), (100, 100), (200, 100)],
    2: [(0, 0), (10, 8), (20, 15), (40, 30), (60, 45), (80, 59), (100, 72), (140, 90), (200, 100)],
    3: [(0, 0), (20, 11), (40, 25), (60, 38), (80, 51), (100, 62), (140, 82), (200, 100)],
    4: [(0, 0), (20, 9), (40, 21), (60, 33), (80, 45), (100, 56), (140, 76), (200, 96)],
    5: [(0, 0), (20, 8), (40, 19), (60, 30), (80, 41), (100, 51), (140, 71), (200, 90)],
    6: [(0, 0), (20, 7), (40, 17), (60, 27), (80, 37), (100, 47), (140, 66), (200, 85)],
    7: [(0, 0), (20, 6), (40, 15), (60, 25), (80, 34), (100, 44), (140, 62), (200, 80)],
}


def valor_deducido(falla, severidad, densidad):
    pts = VD[(falla, severidad)]
    if densidad <= 0:
        return 0.0
    if densidad <= pts[0][0]:
        return pts[0][1] * densidad / pts[0][0]
    if densidad >= pts[-1][0]:
        return float(pts[-1][1])
    ld = math.log10(densidad)
    for (d0, v0), (d1, v1) in zip(pts[:-1], pts[1:]):
        if d0 <= densidad <= d1:
            t = (ld - math.log10(d0)) / (math.log10(d1) - math.log10(d0))
            return v0 + t * (v1 - v0)
    return float(pts[-1][1])


def valor_deducido_corregido(vdt, q):
    pts = VDC[min(max(q, 1), 7)]
    vdt = min(vdt, pts[-1][0])
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= vdt <= x1:
            return y0 + (vdt - x0) / (x1 - x0) * (y1 - y0)
    return float(pts[-1][1])
