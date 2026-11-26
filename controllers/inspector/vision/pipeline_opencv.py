"""
Pipeline clásico de visión (OpenCV) sobre la vista cenital del pavimento.

1. PREPROCESAMIENTO   escala de grises -> CLAHE (iguala el contraste local) -> suavizado gaussiano
2. SEGMENTACIÓN DE PINTURA   HSV: blanco (S baja, V alta) y amarillo (H 15–35) -> se excluye
3. DETECCIÓN DE FISURAS   transformada "black-hat" (cierre − imagen): resalta estructuras
   oscuras y delgadas más angostas que el elemento estructurante -> umbral -> limpieza ->
   esqueleto para estimar la LONGITUD
4. DETECCIÓN DE BACHES    regiones oscuras amplias: umbral respecto al nivel del asfalto
   (mediana − k·MAD) -> apertura/cierre -> contornos con área mínima -> ÁREA en m²
La salida son máscaras y una lista de regiones con sus medidas físicas (gracias a la escala
métrica de la vista cenital). La CNN decide la CLASE; este pipeline aporta la SEGMENTACIÓN
y la MEDICIÓN.
"""
import numpy as np
import cv2

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_K_BH = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def preprocesar(bgr):
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(_CLAHE.apply(gris), (3, 3), 0), gris


def mascara_pintura(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blanco = cv2.inRange(hsv, (0, 0, 175), (179, 45, 255))
    amarillo = cv2.inRange(hsv, (15, 80, 100), (35, 255, 255))
    return cv2.dilate(blanco | amarillo, _K7)


def _limpiar(m, area_min):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= area_min:
            out[lab == i] = 255
    return out


def esqueleto(m):
    sk = np.zeros_like(m); img = m.copy()
    while cv2.countNonZero(img):
        er = cv2.erode(img, _K3)
        sk |= cv2.subtract(img, cv2.dilate(er, _K3))
        img = er
    return sk


def procesar(bgr, valida=None, pxm=200):
    eq, gris = preprocesar(bgr)
    pintura = mascara_pintura(bgr)
    excluir = pintura > 0
    if valida is not None:
        excluir |= ~valida
    # fisuras: estructuras oscuras delgadas
    bh = cv2.morphologyEx(eq, cv2.MORPH_BLACKHAT, _K_BH)
    fis = (bh > 40).astype(np.uint8) * 255
    fis[excluir] = 0
    fis = _limpiar(cv2.morphologyEx(fis, cv2.MORPH_OPEN, _K3), 60)
    # baches: zonas oscuras amplias respecto al asfalto
    ref = gris[~excluir] if (~excluir).any() else gris.ravel()
    med = np.median(ref); mad = np.median(np.abs(ref - med)) + 1
    bac = (gris < med - 4.5 * mad).astype(np.uint8) * 255
    bac[excluir] = 0
    bac = cv2.morphologyEx(cv2.morphologyEx(bac, cv2.MORPH_OPEN, _K7), cv2.MORPH_CLOSE, _K7)
    bac = _limpiar(bac, int(0.02 * pxm * pxm))           # área mínima 0.02 m²
    regiones = []
    for tipo, m in (("fisura", fis), ("bache", bac)):
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            comp = (lab == i).astype(np.uint8) * 255
            r = {"tipo": tipo, "fila": float(cen[i][1]), "col": float(cen[i][0]),
                 "area_m2": st[i, cv2.CC_STAT_AREA] / pxm ** 2}
            if tipo == "fisura":
                r["longitud_m"] = cv2.countNonZero(esqueleto(comp)) / pxm
            regiones.append(r)
    return {"eq": eq, "pintura": pintura, "fisuras": fis, "baches": bac, "blackhat": bh, "regiones": regiones}


def figura(bgr, res):
    """Panel de 4 imágenes para el informe: original | preprocesada | pintura | daños."""
    eq = cv2.cvtColor(res["eq"], cv2.COLOR_GRAY2BGR)
    pin = cv2.cvtColor(res["pintura"], cv2.COLOR_GRAY2BGR)
    dan = bgr.copy()
    dan[res["fisuras"] > 0] = (0, 0, 255)
    dan[res["baches"] > 0] = (0, 200, 255)
    return np.hstack([bgr, eq, pin, dan])
