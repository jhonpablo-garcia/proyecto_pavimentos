"""
Reporte final de la inspección (Etapa 5).

1. Guarda las detecciones (CSV y JSON): id, clase, confianza, x, y, medidas.
2. EVALÚA contra la verdad de terreno (solo posible en simulación):
     - una detección es verdadero positivo (VP) si su centro cae dentro de la placa de un daño
       real (± 0.4 m) que no haya sido emparejado antes; si no, es falso positivo (FP)
     - daño real sin detección = falso negativo (FN)
     precisión = VP/(VP+FP)   exhaustividad (recall) = VP/(VP+FN)   F1 = 2PR/(P+R)
     exactitud de clase = fracción de VP con la clase correcta
     error de ubicación = distancia entre el centro detectado y el real
   Se reporta también el recall sobre los daños "observables" (los que pasaron por el campo
   de visión de la cámara).
3. ÍNDICE DE CONDICIÓN por tramo de 10 m (simplificado, inspirado en el PCI - ASTM D6433):
     IC = 100 − Σ deducciones,  fisura 4 pts/m, piel de cocodrilo 15 pts/m², bache 25 pts/m² (mín. 8)
     Bueno ≥ 85 | Regular 60–85 | Malo < 60
4. Dibuja el MAPA DE DAÑOS sobre el ortomosaico.
"""
import csv, json, math, os
import numpy as np
import cv2
import config as C

COLOR = {"fisura": (0, 0, 255), "piel_cocodrilo": (255, 0, 200), "bache": (0, 165, 255)}


def _clase_real(c):
    return "fisura" if c.startswith("fisura") else c


def evaluar(det, verdad, cubierto, x0, y1, pxm):
    usados, filas = set(), []
    for d in sorted(det, key=lambda d: -d["confianza"]):
        mejor, dist = None, 1e9
        for g in verdad:
            h = g["tam_placa_m"] / 2 + 0.4
            if g["id"] in usados or abs(d["x"] - g["x"]) > h or abs(d["y"] - g["y"]) > h:
                continue
            dd = math.hypot(d["x"] - g["x"], d["y"] - g["y"])
            if dd < dist:
                mejor, dist = g, dd
        if mejor:
            usados.add(mejor["id"])
            d["real_id"] = mejor["id"]; d["real_clase"] = _clase_real(mejor["clase"]); d["error_ubicacion_m"] = round(dist, 2)
        filas.append(d)
    # observabilidad de cada daño real: fracción de su placa cubierta por el ortomosaico
    obs = []
    for g in verdad:
        h = g["tam_placa_m"] / 2
        u0, u1 = int((g["x"] - h - x0) * pxm), int((g["x"] + h - x0) * pxm)
        v0, v1 = int((y1 - g["y"] - h) * pxm), int((y1 - g["y"] + h) * pxm)
        frac = (cubierto[max(v0, 0):v1, max(u0, 0):u1] > 0).mean() if v1 > 0 and u1 > 0 else 0
        g["observado"] = bool(frac >= 0.5); obs.append(g)
    vp = [d for d in filas if "real_id" in d]
    fp = len(filas) - len(vp); fn = len(verdad) - len(vp)
    n_obs = sum(g["observado"] for g in obs); vp_obs = sum(1 for d in vp if next(g for g in obs if g["id"] == d["real_id"])["observado"])
    P = len(vp) / max(1, len(filas)); R = len(vp) / max(1, len(verdad))
    met = {"detecciones": len(filas), "danos_reales": len(verdad), "danos_observables": n_obs,
           "VP": len(vp), "FP": fp, "FN": fn, "precision": round(P, 3), "recall": round(R, 3),
           "f1": round(0 if P + R == 0 else 2 * P * R / (P + R), 3),
           "recall_observables": round(vp_obs / max(1, n_obs), 3),
           "exactitud_clase": round(sum(d["clase"] == d["real_clase"] for d in vp) / max(1, len(vp)), 3),
           "error_ubicacion_medio_m": round(float(np.mean([d["error_ubicacion_m"] for d in vp])) if vp else 0, 3)}
    por_clase = {}
    for c in C.CLASES[1:]:
        reales = [g for g in verdad if _clase_real(g["clase"]) == c]
        acert = [d for d in vp if d["real_clase"] == c and d["clase"] == c]
        por_clase[c] = {"reales": len(reales), "detectados_clase_correcta": len(acert)}
    met["por_clase"] = por_clase
    return filas, met


def indice_condicion(det, x_min, x_max, tramo=10.0):
    out = []
    for xa in np.arange(x_min, x_max, tramo):
        for carril, (ya, yb) in (("derecho", (-C.MEDIO_ANCHO_CALZADA, 0)), ("izquierdo", (0, C.MEDIO_ANCHO_CALZADA))):
            ded = 0.0
            for d in det:
                if xa <= d["x"] < xa + tramo and ya <= d["y"] < yb:
                    if d["clase"] == "fisura":
                        ded += 4 * d.get("longitud_m", 1.0)
                    elif d["clase"] == "piel_cocodrilo":
                        ded += 15 * d.get("area_m2", 0.5)
                    else:
                        ded += max(8, 25 * d.get("area_m2", 0.2))
            ic = max(0.0, 100 - ded)
            out.append({"tramo_inicio_m": round(float(xa), 1), "carril": carril, "IC": round(ic, 1),
                        "estado": "Bueno" if ic >= 85 else ("Regular" if ic >= 60 else "Malo")})
    return out


def mapa(detector, det, verdad, archivo):
    m = detector.mosaico.copy()
    m[detector.cubierto == 0] = (60, 90, 60)
    pxm, x0, y1 = 100, detector.x0, detector.y1
    def px(x, y):
        return int((x - x0) * pxm), int((y1 - y) * pxm)
    for g in verdad:
        h = g["tam_placa_m"] / 2
        cv2.rectangle(m, px(g["x"] - h, g["y"] + h), px(g["x"] + h, g["y"] - h), (0, 255, 0), 2)
    for d in det:
        xa, xb, ya, yb = d["caja"]
        col = COLOR[d["clase"]]
        cv2.rectangle(m, px(xa, yb), px(xb, ya), col, 4)
        cv2.putText(m, f"{d['id']}:{d['clase'][:5]} {d['confianza']:.2f}", (px(xa, yb)[0], px(xa, yb)[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    mitad = m.shape[1] // 2                       # dos filas de 50 m para que se lea mejor
    img = np.vstack([m[:, :mitad], np.full((30, mitad, 3), 255, np.uint8), m[:, mitad:2 * mitad]])
    cv2.imwrite(archivo, cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


def generar(detector, carpeta):
    os.makedirs(carpeta, exist_ok=True)
    det = detector.resultados()
    verdad = json.load(open(C.ARCHIVO_DANOS_VERDAD, encoding="utf-8"))["danos"]
    det, met = evaluar(det, verdad, detector.cubierto, detector.x0, detector.y1, 100)
    ic = indice_condicion(det, C.MUNDO["x_min"], C.MUNDO["x_max"])
    with open(os.path.join(carpeta, "danos_detectados.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "clase", "confianza", "x_m", "y_m", "longitud_m", "area_m2", "real_id", "real_clase", "error_ubicacion_m"])
        for d in det:
            w.writerow([d["id"], d["clase"], d["confianza"], d["x"], d["y"], d.get("longitud_m", ""), d.get("area_m2", ""),
                        d.get("real_id", ""), d.get("real_clase", ""), d.get("error_ubicacion_m", "")])
    json.dump({"detecciones": det, "metricas": met, "indice_condicion": ic,
               "ms_vision_promedio": round(float(np.mean(detector.ms)), 2) if detector.ms else None},
              open(os.path.join(carpeta, "reporte_inspeccion.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(os.path.join(carpeta, "indice_condicion.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ic[0].keys())); w.writeheader(); w.writerows(ic)
    cv2.imwrite(os.path.join(carpeta, "ortomosaico.jpg"), cv2.resize(detector.mosaico, None, fx=0.5, fy=0.5))
    mapa(detector, det, verdad, os.path.join(carpeta, "mapa_danos.jpg"))
    return det, met
