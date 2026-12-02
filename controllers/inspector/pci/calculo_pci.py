"""
Cálculo automático del Índice de Condición del Pavimento (PCI) — ASTM D6433.

Entrada: daños detectados por el robot (clase, posición, longitud o área).
Salida:  PCI por unidad de muestreo y de la sección, clasificación, interpretación y
         recomendación de intervención, en JSON, CSV, figura PNG y reporte HTML.

PROCEDIMIENTO (ASTM D6433, secciones 9 y 10):
 1. La sección se divide en UNIDADES DE MUESTREO de 225 ± 90 m² (aquí: tramos de 25 m × 7 m = 175 m²).
 2. Para cada unidad, cada falla se agrupa por TIPO y SEVERIDAD y se suma su CANTIDAD
    (piel de cocodrilo en m², fisuras en m, baches en número).
 3. DENSIDAD = cantidad / área de la unidad × 100 (%).
 4. VALOR DEDUCIDO (VD) de cada combinación tipo-severidad, con las curvas de la norma.
 5. Número máximo admisible de deducidos:  m = 1 + (9/98)·(100 − VDmáx) ≤ 10.
    Se conservan los m mayores (el último multiplicado por la parte decimal de m).
 6. Iteración: q = número de VD > 2,0; VDT = suma de VD; VDC = f(VDT, q).
    Se reemplaza el menor VD > 2,0 por 2,0 y se repite hasta q = 1.
 7. PCI = 100 − VDC máximo.
 8. PCI de la sección = promedio ponderado por área de las unidades.

SEVERIDAD (estimada a partir de lo que mide el robot; ver informe, Sección de supuestos):
 - Fisura longitudinal / transversal: según el ancho medio w (ASTM: L < 10 mm, M 10–75 mm, H > 75 mm).
   Si no hay medición de ancho, se adopta M (ancho típico de 10–25 mm en las fisuras simuladas).
 - Piel de cocodrilo: M (patrón de bloques definido, sin desprendimiento verificable por cámara).
 - Bache: tabla de ASTM D6433 con el diámetro equivalente d = √(4A/π) y una profundidad supuesta
   de 25–50 mm (la cámara no mide profundidad): d < 200 mm → L, 200–450 mm → M, > 450 mm → H.
"""
import base64, csv, io, json, math, os
import numpy as np
from pci.curvas_astm import valor_deducido, valor_deducido_corregido

LARGO_UNIDAD = 25.0
NOMBRE_FALLA = {"piel_cocodrilo": "Piel de cocodrilo (1)", "fisura": "Fisura long./transv. (10)", "bache": "Bache (13)"}
UNIDAD_FALLA = {"piel_cocodrilo": "m²", "fisura": "m", "bache": "und"}

# Escala de clasificación del PCI (ASTM D6433)
ESCALA = [
    (85, 100, "Excelente", "#1a7f37"),
    (70, 85, "Muy bueno", "#57b33e"),
    (55, 70, "Bueno", "#b5d334"),
    (40, 55, "Regular", "#f2d024"),
    (25, 40, "Malo", "#f08a24"),
    (10, 25, "Muy malo", "#d73a2b"),
    (0, 10, "Fallado", "#7a1c14"),
]

# Criterio de intervención por rango de PCI (práctica de gestión de pavimentos)
INTERVENCION = [
    (85, "Mantenimiento rutinario",
     "Conservación rutinaria: limpieza, drenaje y sellado puntual de fisuras finas. No requiere intervención estructural."),
    (70, "Mantenimiento preventivo",
     "Sellado de fisuras y tratamiento superficial (lechada asfáltica / slurry seal o sello asfáltico) para impermeabilizar "
     "la carpeta y frenar el deterioro."),
    (55, "Mantenimiento correctivo",
     "Bacheo superficial y profundo de las zonas dañadas, sellado de fisuras y, según extensión, microaglomerado en frío."),
    (40, "Rehabilitación",
     "Fresado de la carpeta deteriorada y recapeo (refuerzo asfáltico), con reparación previa de baches y zonas con piel "
     "de cocodrilo."),
    (25, "Rehabilitación mayor",
     "Refuerzo estructural o reciclado del pavimento; evaluar la capacidad de la base y subrasante."),
    (0, "Reconstrucción",
     "Reconstrucción total del pavimento (base y carpeta), previa evaluación estructural."),
]

# Opciones de reparación por falla y severidad (ASTM D6433, Apéndice X1)
REPARACION = {
    ("piel_cocodrilo", "L"): "No hacer nada; sello superficial; sobrecarpeta",
    ("piel_cocodrilo", "M"): "Parcheo parcial o profundo; sobrecarpeta; reconstrucción",
    ("piel_cocodrilo", "H"): "Parcheo profundo; sobrecarpeta; reconstrucción",
    ("fisura", "L"): "No hacer nada; sellado de fisuras > 3 mm",
    ("fisura", "M"): "Sellado de fisuras",
    ("fisura", "H"): "Sellado de fisuras; parcheo parcial",
    ("bache", "L"): "No hacer nada; parcheo parcial o profundo",
    ("bache", "M"): "Parcheo parcial o profundo",
    ("bache", "H"): "Parcheo profundo",
}


def clasificar(pci):
    for a, b, nombre, color in ESCALA:
        if pci >= a:
            return nombre, color
    return ESCALA[-1][2], ESCALA[-1][3]


def intervencion(pci):
    for umbral, nombre, detalle in INTERVENCION:
        if pci >= umbral:
            return nombre, detalle
    return INTERVENCION[-1][1], INTERVENCION[-1][2]


# ------------------------------------------------------------------ severidad y cantidad
def severidad_y_cantidad(d):
    c = d["clase"]
    if c == "fisura":
        largo = d.get("longitud_m") or max(0.3, math.hypot(d["caja"][1] - d["caja"][0], d["caja"][3] - d["caja"][2]) * 0.8)
        w = d.get("ancho_mm")
        sev = "M" if w is None else ("L" if w < 10 else ("M" if w <= 75 else "H"))
        return sev, float(largo)
    if c == "piel_cocodrilo":
        area = d.get("area_m2") or (d["caja"][1] - d["caja"][0]) * (d["caja"][3] - d["caja"][2]) * 0.6
        return "M", float(area)
    # bache
    area = d.get("area_m2") or 0.2
    diam = math.sqrt(4 * area / math.pi) * 1000            # mm
    if diam > 750:                                          # ASTM: área / 0,5 m² = n.º de baches, severidad H
        return "H", area / 0.5
    return ("L" if diam < 200 else ("M" if diam <= 450 else "H")), 1.0


# ------------------------------------------------------------------ PCI de una unidad
def pci_unidad(fallas, area):
    """fallas: dict {(tipo, severidad): cantidad}. Devuelve (pci, detalle)."""
    filas = []
    for (tipo, sev), cant in sorted(fallas.items()):
        dens = cant / area * 100
        filas.append({"falla": tipo, "severidad": sev, "cantidad": round(cant, 2), "unidad": UNIDAD_FALLA[tipo],
                      "densidad_pct": round(dens, 3), "vd": round(valor_deducido(tipo, sev, dens), 2),
                      "reparacion": REPARACION[(tipo, sev)]})
    vds = sorted([f["vd"] for f in filas], reverse=True)
    if not vds or vds[0] <= 0:
        return 100.0, {"filas": filas, "m": None, "iteraciones": [], "vdc_max": 0.0}
    m = min(10.0, 1 + 9 / 98 * (100 - vds[0]))
    n = int(m)
    usados = vds[:n]
    if len(vds) > n:                                         # fracción del siguiente deducido
        usados.append(vds[n] * (m - n))
    iters = []
    actual = list(usados)
    while True:
        q = sum(1 for v in actual if v > 2.0)
        vdt = sum(actual)
        vdc = valor_deducido_corregido(vdt, max(q, 1))
        iters.append({"valores": [round(v, 2) for v in actual], "VDT": round(vdt, 2), "q": q, "VDC": round(vdc, 2)})
        if q <= 1:
            break
        i = min((i for i, v in enumerate(actual) if v > 2.0), key=lambda i: actual[i])
        actual[i] = 2.0
    vdc_max = max(it["VDC"] for it in iters)
    vdc_max = max(vdc_max, vds[0])                           # ASTM: el VDC no puede ser menor que el VD máximo
    return max(0.0, 100 - vdc_max), {"filas": filas, "m": round(m, 2), "iteraciones": iters, "vdc_max": round(vdc_max, 2)}


# ------------------------------------------------------------------ PCI de la sección
def calcular(detecciones, x_min, x_max, ancho):
    unidades = []
    x = x_min; k = 1
    while x < x_max - 1e-6:
        xb = min(x + LARGO_UNIDAD, x_max)
        area = (xb - x) * ancho
        fallas = {}
        for d in detecciones:
            if x <= d["x"] < xb or (xb == x_max and d["x"] == x_max):
                sev, cant = severidad_y_cantidad(d)
                fallas[(d["clase"], sev)] = fallas.get((d["clase"], sev), 0.0) + cant
        pci, det = pci_unidad(fallas, area)
        clas, color = clasificar(pci)
        interv, detalle = intervencion(pci)
        unidades.append({"unidad": f"UM-{k:02d}", "x_inicio": round(x, 1), "x_fin": round(xb, 1), "area_m2": round(area, 1),
                         "PCI": round(pci, 1), "clasificacion": clas, "color": color, "intervencion": interv,
                         "detalle_intervencion": detalle, **det})
        x = xb; k += 1
    area_total = sum(u["area_m2"] for u in unidades)
    pci_sec = sum(u["PCI"] * u["area_m2"] for u in unidades) / area_total
    clas, color = clasificar(pci_sec)
    interv, detalle = intervencion(pci_sec)
    return {"norma": "ASTM D6433", "area_total_m2": round(area_total, 1), "largo_unidad_m": LARGO_UNIDAD,
            "PCI_seccion": round(pci_sec, 1), "clasificacion": clas, "color": color, "intervencion": interv,
            "detalle_intervencion": detalle, "unidades": unidades,
            "escala": [{"desde": a, "hasta": b, "clasificacion": n} for a, b, n, _ in ESCALA],
            "criterio_intervencion": [{"PCI_min": u, "intervencion": n, "descripcion": t} for u, n, t in INTERVENCION]}


# ------------------------------------------------------------------ salidas
def _figura(res, archivo):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 1]})
    us = res["unidades"]
    for a, b, n, c in ESCALA:
        ax.axhspan(a, b, color=c, alpha=0.18, lw=0)
        ax.text(len(us) - 0.45, (a + b) / 2, n, va="center", fontsize=7, color="0.25")
    barras = ax.bar(range(len(us)), [u["PCI"] for u in us], color=[u["color"] for u in us], edgecolor="k", width=0.6)
    for b, u in zip(barras, us):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{u['PCI']:.0f}\n{u['clasificacion']}",
                ha="center", fontsize=8, weight="bold")
    ax.axhline(res["PCI_seccion"], ls="--", color="k", lw=1)
    ax.text(-0.45, res["PCI_seccion"] + 1.5, f"PCI sección = {res['PCI_seccion']:.0f}", fontsize=8)
    ax.set_xticks(range(len(us)), [f"{u['unidad']}\n{u['x_inicio']:.0f}–{u['x_fin']:.0f} m" for u in us])
    ax.set_ylim(0, 110); ax.set_xlim(-0.6, len(us) - 0.1); ax.set_ylabel("PCI")
    ax.set_title("PCI por unidad de muestreo (ASTM D6433)")
    ax2.axis("off")
    ax2.text(0.0, 0.98, "Escala PCI", weight="bold", va="top", transform=ax2.transAxes)
    for i, (a, b, n, c) in enumerate(ESCALA):
        y = 0.88 - i * 0.12
        ax2.add_patch(plt.Rectangle((0, y - 0.04), 0.12, 0.08, color=c, transform=ax2.transAxes))
        ax2.text(0.16, y, f"{a}–{b}  {n}", va="center", transform=ax2.transAxes, fontsize=8.5)
    fig.tight_layout(); fig.savefig(archivo, dpi=150); plt.close(fig)


def _html(res, img_png):
    b64 = base64.b64encode(open(img_png, "rb").read()).decode()
    filas_u = "".join(
        f"<tr><td>{u['unidad']}</td><td>{u['x_inicio']:.0f} – {u['x_fin']:.0f}</td><td>{u['area_m2']:.0f}</td>"
        f"<td><b>{u['PCI']:.0f}</b></td><td style='background:{u['color']};color:#fff'><b>{u['clasificacion']}</b></td>"
        f"<td>{u['intervencion']}</td></tr>" for u in res["unidades"])
    hojas = ""
    for u in res["unidades"]:
        f = "".join(f"<tr><td>{x['falla'].replace('_', ' ')}</td><td>{x['severidad']}</td><td>{x['cantidad']} {x['unidad']}</td>"
                    f"<td>{x['densidad_pct']:.2f}</td><td>{x['vd']:.1f}</td><td>{x['reparacion']}</td></tr>" for x in u["filas"])
        it = "".join(f"<tr><td>{i + 1}</td><td>{', '.join(f'{v:.1f}' for v in t['valores'])}</td><td>{t['VDT']:.1f}</td>"
                     f"<td>{t['q']}</td><td>{t['VDC']:.1f}</td></tr>" for i, t in enumerate(u["iteraciones"]))
        hojas += (f"<h3>{u['unidad']} · x = {u['x_inicio']:.0f} a {u['x_fin']:.0f} m · área {u['area_m2']:.0f} m²</h3>"
                  f"<table><tr><th>Falla</th><th>Sev.</th><th>Cantidad</th><th>Densidad (%)</th><th>VD</th><th>Opción de reparación</th></tr>{f}</table>"
                  + (f"<p>m = 1 + (9/98)(100 − VDmáx) = <b>{u['m']}</b></p><table><tr><th>#</th><th>Valores deducidos</th>"
                     f"<th>VDT</th><th>q</th><th>VDC</th></tr>{it}</table>" if u["iteraciones"] else "<p>Sin fallas registradas.</p>")
                  + f"<p class='res'>VDC máx = {u['vdc_max']:.1f} → <b>PCI = 100 − {u['vdc_max']:.1f} = {u['PCI']:.0f}</b> "
                    f"({u['clasificacion']}) · Intervención: <b>{u['intervencion']}</b></p>")
    esc = "".join(f"<tr><td style='background:{c};color:#fff'><b>{n}</b></td><td>{a} – {b}</td></tr>" for a, b, n, c in ESCALA)
    crit = "".join(f"<tr><td>≥ {u}</td><td><b>{n}</b></td><td>{t}</td></tr>" for u, n, t in INTERVENCION)
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Reporte PCI</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;color:#222;padding:0 16px}}
h1{{margin-bottom:0}} .sub{{color:#666;margin-top:4px}} table{{border-collapse:collapse;width:100%;margin:8px 0 14px}}
th,td{{border:1px solid #ccc;padding:5px 8px;font-size:14px;text-align:left}} th{{background:#f0f2f5}}
.big{{display:flex;gap:18px;align-items:center;margin:18px 0}} .pci{{font-size:56px;font-weight:700}}
.chip{{padding:10px 18px;border-radius:8px;color:#fff;font-size:22px;font-weight:700}} .res{{background:#f6f8fa;padding:8px}}
.nota{{font-size:12.5px;color:#555}}</style></head><body>
<h1>Reporte de evaluación del pavimento — PCI</h1>
<p class="sub">Inspección automática del robot inspector · Norma ASTM D6433 · Área evaluada {res['area_total_m2']:.0f} m² ·
{len(res['unidades'])} unidades de muestreo de {res['largo_unidad_m']:.0f} m</p>
<div class="big"><div class="pci">PCI = {res['PCI_seccion']:.0f}</div>
<div class="chip" style="background:{res['color']}">{res['clasificacion']}</div></div>
<p><b>Interpretación:</b> el valor de {res['PCI_seccion']:.0f} ubica a la sección en la categoría
<b>{res['clasificacion']}</b> de la escala ASTM D6433. <b>Intervención recomendada:</b> {res['intervencion']} —
{res['detalle_intervencion']}</p>
<img src="data:image/png;base64,{b64}" style="width:100%">
<h2>Resumen por unidad de muestreo</h2>
<table><tr><th>Unidad</th><th>Tramo (m)</th><th>Área (m²)</th><th>PCI</th><th>Clasificación</th><th>Intervención</th></tr>{filas_u}</table>
<h2>Escala de clasificación</h2><table><tr><th>Clasificación</th><th>Rango de PCI</th></tr>{esc}</table>
<h2>Criterio de intervención</h2><table><tr><th>PCI</th><th>Intervención</th><th>Descripción</th></tr>{crit}</table>
<h2>Hojas de cálculo por unidad</h2>{hojas}
<p class="nota"><b>Supuestos:</b> la severidad se estimó con las mediciones del robot (ancho de fisura en la vista cenital;
diámetro equivalente de los baches con una profundidad supuesta de 25–50 mm). Las curvas de valor deducido y de
corrección son una digitalización aproximada de las gráficas de ASTM D6433 (archivo pci/curvas_astm.py) y deben
verificarse con la norma para un estudio profesional.</p></body></html>"""


def generar(detecciones, mundo, carpeta):
    """Calcula el PCI y escribe pci.json, pci_unidades.csv, pci.png y reporte_pci.html en `carpeta`."""
    os.makedirs(carpeta, exist_ok=True)
    det = [d for d in detecciones if d.get("clase") in ("fisura", "piel_cocodrilo", "bache")]
    res = calcular(det, mundo["x_min"], mundo["x_max"], mundo["ancho_calzada"])
    json.dump(res, open(os.path.join(carpeta, "pci.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(os.path.join(carpeta, "pci_unidades.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["unidad", "x_inicio", "x_fin", "area_m2", "falla", "severidad", "cantidad", "unidad_medida",
                    "densidad_pct", "valor_deducido", "VDC_max", "PCI", "clasificacion", "intervencion"])
        for u in res["unidades"]:
            for x in u["filas"] or [{"falla": "-", "severidad": "-", "cantidad": 0, "unidad": "-", "densidad_pct": 0, "vd": 0}]:
                w.writerow([u["unidad"], u["x_inicio"], u["x_fin"], u["area_m2"], x["falla"], x["severidad"], x["cantidad"],
                            x["unidad"], x["densidad_pct"], x["vd"], u["vdc_max"], u["PCI"], u["clasificacion"], u["intervencion"]])
    png = os.path.join(carpeta, "pci.png")
    _figura(res, png)
    with open(os.path.join(carpeta, "reporte_pci.html"), "w", encoding="utf-8") as f:
        f.write(_html(res, png))
    return res


def imprimir(res):
    print(f"[PCI] ===== Evaluación ASTM D6433: {len(res['unidades'])} unidades de muestreo, {res['area_total_m2']:.0f} m² =====")
    for u in res["unidades"]:
        print(f"[PCI] {u['unidad']} ({u['x_inicio']:+.0f} a {u['x_fin']:+.0f} m): PCI = {u['PCI']:5.1f}  {u['clasificacion']:10s} -> {u['intervencion']}")
    print(f"[PCI] SECCIÓN: PCI = {res['PCI_seccion']:.1f} ({res['clasificacion']}) -> {res['intervencion']}")
