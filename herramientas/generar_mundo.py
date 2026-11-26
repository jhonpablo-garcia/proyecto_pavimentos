"""
Generador del mundo "Avenida urbana de Huancayo" para el robot inspector de pavimentos.

Crea, a partir de los parámetros de abajo:
  worlds/textures/via_tramo.jpg            textura de 10 m de calzada (se repite a lo largo)
  worlds/textures/danos[_<mundo>]/dano_XX.png   una placa con transparencia por cada daño
  worlds/via_huancayo.wbt                  el mundo de Webots completo
  datos/danos_verdad.json                  verdad de terreno de los daños (posición, tipo, medida)
  datos/mundo.json                         mapa conocido por el robot (calzada, autos, postes)

Uso:  python herramientas/generar_mundo.py            (largo por defecto: 100 m)
      python herramientas/generar_mundo.py --largo 60
"""
import argparse, json, math, os
import numpy as np
import cv2

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(RAIZ, "worlds", "textures")
DAN = os.path.join(TEX, "danos")

ANCHO_CALZADA = 7.0          # dos carriles de 3.5 m
ANCHO_VEREDA = 2.5
ALTO_VEREDA = 0.15
TRAMO_TEX = 10.0             # m de calzada por repetición de textura
Y_POSTE = 3.95               # postes de alumbrado junto al sardinel
RADIO_POSTE = 0.10
LADO_EDIFICIOS = -1          # -1: solo edificios del lado sur (al frente de la cámara)
W3 = "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects"


# =============================================================== texturas
def ruido_periodico(h, w, rng, pendiente=1.6):
    """Ruido fractal periódico (se repite sin costuras al unir tramos)."""
    f = np.fft.fft2(rng.standard_normal((h, w)))
    ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.fftfreq(w)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    img = np.real(np.fft.ifft2(f / k ** pendiente))
    return (img - img.mean()) / img.std()


def textura_calzada(rng, pxm_x=204.8, w=2048, h=1024):
    """Tramo de 10 m x 7 m: asfalto + bordes blancos + eje amarillo discontinuo."""
    g = 82 + 8 * ruido_periodico(h, w, rng) + 5 * ruido_periodico(h, w, rng, 0.6)
    agregado = rng.random((h, w)) < 0.03
    g[agregado] += rng.uniform(20, 50, agregado.sum())
    img = np.dstack([g, g * 1.01, g * 1.03])
    pxm_y = h / ANCHO_CALZADA
    def fila(y):                      # y en m (−3.5 abajo .. +3.5 arriba) -> fila de imagen
        return int(round((ANCHO_CALZADA / 2 - y) * pxm_y))
    blanco, amarillo = (232, 232, 232), (35, 185, 225)
    for yb in (3.3, -3.3):            # líneas de borde continuas (0.12 m)
        cv2.rectangle(img, (0, fila(yb + 0.06)), (w, fila(yb - 0.06)), blanco, -1)
    for x0 in (0.5, 5.5):             # eje central: 3 m pintado, 2 m libre
        cv2.rectangle(img, (int(x0 * pxm_x), fila(0.07)), (int((x0 + 3) * pxm_x), fila(-0.07)), amarillo, -1)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    cv2.imwrite(os.path.join(TEX, "via_tramo.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _grieta(img, pts, ancho, rng):
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 5))
        p = np.stack([np.linspace(x1, x2, n) + rng.normal(0, 1, n),
                      np.linspace(y1, y2, n) + rng.normal(0, 1, n)], 1).astype(np.int32)
        w = max(2, int(ancho * rng.uniform(0.7, 1.3)))
        cv2.polylines(img, [p], False, (30, 30, 32, 140), w + 4, cv2.LINE_AA)   # borde desgastado
        cv2.polylines(img, [p], False, (10, 10, 12, 255), w, cv2.LINE_AA)       # grieta


def _camino(p0, ang, largo, rng, paso=18, giro=0.18):
    pts, (x, y) = [p0], p0
    for _ in range(max(2, int(largo / paso))):
        ang += rng.normal(0, giro); x += paso * math.cos(ang); y += paso * math.sin(ang); pts.append((x, y))
    return pts


def placa_dano(clase, tam_m, rng, px=512):
    """Imagen RGBA de tam_m x tam_m; alfa = 0 fuera del daño (se ve el asfalto de la vía)."""
    img = np.zeros((px, px, 4), np.uint8); pxm = px / tam_m; c = px / 2
    if clase.startswith("fisura"):
        L = rng.uniform(0.75, 0.9) * px
        ang = (0.0 if clase.endswith("longitudinal") else math.pi / 2) + rng.normal(0, 0.12)
        p0 = (c - 0.5 * L * math.cos(ang), c - 0.5 * L * math.sin(ang))
        pts = _camino(p0, ang, L, rng)
        # al dibujar, la capa de mayor alfa domina
        _grieta(img, pts, 0.012 * pxm, rng)
        for _ in range(rng.integers(1, 3)):
            k = rng.integers(1, len(pts) - 1)
            _grieta(img, _camino(pts[k], ang + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0), L * 0.2, rng), 0.009 * pxm, rng)
        medida = {"longitud_m": round(L / pxm, 2)}
    elif clase == "piel_cocodrilo":
        h = 0.42 * px
        mask = np.zeros((px, px), np.uint8)
        cv2.ellipse(mask, (int(c), int(c)), (int(h), int(h * rng.uniform(0.7, 0.9))), rng.uniform(0, 40), 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (51, 51), 0)
        img[..., :3] = 30; img[..., 3] = (mask * 0.25).astype(np.uint8)          # leve oscurecimiento
        sub = cv2.Subdiv2D((0, 0, px, px))
        for p in rng.uniform(c - h, c + h, (int(40 * (tam_m ** 2) * 0.8) + 25, 2)):
            sub.insert((float(p[0]), float(p[1])))
        facets, _ = sub.getVoronoiFacetList([])
        for f in facets:
            f = np.array(f); ctr = f.mean(0)
            if math.hypot(*(ctr - c)) > 0.85 * h:
                continue
            for a, b in zip(f, np.roll(f, -1, 0)):
                _grieta(img, [tuple(a), tuple(b)], 0.009 * pxm, rng)
        medida = {"area_m2": round(math.pi * (0.85 * h / pxm) ** 2 * 0.8, 2)}
    else:  # bache
        R = rng.uniform(0.28, 0.4) * px
        ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        rad = R * (1 + sum(rng.normal(0, 0.09) * np.sin(k * ang + rng.uniform(0, 6.28)) for k in range(2, 6)))
        poly = np.stack([c + rad * np.cos(ang), c + rad * 0.82 * np.sin(ang)], 1).astype(np.int32)
        m = np.zeros((px, px), np.uint8); cv2.fillPoly(m, [poly], 255)
        borde = cv2.dilate(m, np.ones((21, 21), np.uint8)) - m
        piedras = np.clip(36 + rng.normal(0, 16, (px, px)), 0, 255)
        sombra = cv2.GaussianBlur(cv2.dilate(m, np.ones((9, 9), np.uint8)), (31, 31), 0)
        img[..., 0] = img[..., 1] = img[..., 2] = piedras.astype(np.uint8)
        img[..., 3] = np.maximum(sombra * 0.55, m).astype(np.uint8)
        img[borde > 0, :3] = 125; img[borde > 0, 3] = 160                     # borde desgranado claro
        medida = {"area_m2": round(cv2.countNonZero(m) / pxm ** 2, 2), "diametro_m": round(2 * R / pxm, 2)}
    return img, medida


# =============================================================== distribución de la escena
def escena(largo, rng):
    x0, x1 = -largo / 2, largo / 2
    e = {"largo": largo, "x_min": x0, "x_max": x1, "ancho_calzada": ANCHO_CALZADA}
    # postes cada 12 m, alternados entre veredas (siempre hay 2-3 a menos de 10 m del robot)
    e["postes"] = [[round(x, 2), Y_POSTE if i % 2 == 0 else -Y_POSTE]
                   for i, x in enumerate(np.arange(x0 + 4, x1 - 1, 6.0))]
    # autos estacionados junto al sardinel (conocidos en el mapa)
    # (proto, x, y, yaw, voladizo trasero, largo delante del eje trasero, ancho, color)
    # Los vehículos de Webots tienen su origen en el EJE TRASERO, no en el centro.
    autos = [("ToyotaPriusSimple", -0.25 * largo, 2.45, 0, 1.0, 3.7, 1.85, "0.55 0.07 0.07"),
             ("TeslaModel3Simple", -0.05 * largo, -2.45, math.pi, 1.0, 3.9, 1.95, "0.1 0.25 0.55"),
             ("CitroenCZeroSimple", 0.30 * largo, 2.55, 0, 0.6, 3.0, 1.6, None)]
    e["autos"] = []
    for p, x, y, yaw, atras, adelante, w, col in autos:
        xa, xb = (x - atras, x + adelante) if abs(yaw) < 1 else (x - adelante, x + atras)
        e["autos"].append({"proto": p, "x": round(x, 2), "y": y, "yaw": yaw, "color": col,
                           "caja": [round(xa - 0.1, 2), round(xb + 0.1, 2), round(y - w / 2 - 0.1, 2), round(y + w / 2 + 0.1, 2)]})
    # zona de obra (conos) en el carril derecho: NO está en el mapa del robot
    xo = 0.17 * largo
    e["conos"] = [[round(xo + dx, 2), round(y, 2)] for dx, y in
                  [(-1.2, -2.9), (-0.6, -2.3), (0.0, -1.7), (0.6, -1.7), (1.2, -1.7), (1.8, -2.3), (2.4, -2.9)]]
    e["cruce"] = round(0.08 * largo, 2)                     # cruce peatonal (cebra)
    e["peatones"] = [
        {"nombre": "peaton_cebra", "tray": f"{e['cruce']} -5.2, {e['cruce']} 5.2", "vel": 0.7, "color": "0.95 0.45 0.05"},
        {"nombre": "peaton_cruza", "tray": f"{round(-0.32 * largo, 2)} 5.0, {round(-0.30 * largo, 2)} -5.0", "vel": 0.5, "color": "0.2 0.3 0.8"},
        {"nombre": "peaton_vereda", "tray": f"{round(x0 + 6, 2)} -5.3, {round(x1 - 6, 2)} -5.3", "vel": 0.9, "color": "0.6 0.1 0.5"},
    ]
    # daños: en las huellas de rodadura de cada carril (|y| entre 1.0 y 2.5 m)
    tipos = ["fisura_longitudinal", "fisura_transversal", "piel_cocodrilo", "bache"]
    danos, xs = [], np.arange(x0 + 5, x1 - 4, 3.1)
    for i, x in enumerate(xs):
        carril = -1 if i % 2 == 0 else 1
        x = x + rng.uniform(-0.8, 0.8)
        y = carril * rng.uniform(1.1, 2.3)
        if any(abs(x - c[0]) < 3.0 and abs(y - c[1]) < 1.5 for c in e["conos"]) and rng.random() < 0.5:
            pass                                           # algunos daños quedan dentro de la zona de obra
        if any(a["caja"][0] - 0.5 < x < a["caja"][1] + 0.5 and np.sign(a["y"]) == carril for a in e["autos"]):
            y = carril * 1.0                                # no debajo de un auto
        tipo = tipos[i % 4] if i % 7 != 6 else tipos[rng.integers(0, 4)]
        tam = {"fisura_longitudinal": 2.0, "fisura_transversal": 1.6, "piel_cocodrilo": 1.4, "bache": 1.0}[tipo]
        danos.append({"id": i + 1, "clase": tipo, "x": round(float(x), 2), "y": round(float(y), 2),
                      "tam_placa_m": tam, "yaw": round(float(rng.uniform(-0.15, 0.15)), 3)})
    e["danos"] = danos
    # edificios: bloques de fachada continua a ambos lados
    estilos = ["classic building", "old building", "residential building", "brick building", "office building",
               "old house", "tall house", "concrete building", "red and white building", "windowed building"]
    edif, k = [], 0
    for lado in (1, -1):
        x = x0 - 2
        while x < x1 + 2:
            frente = float(rng.uniform(9, 16)); fondo = float(rng.uniform(8, 12))
            if rng.random() < 0.15:
                x += 4; continue                           # pasaje entre edificios
            y_in = lado * (3.5 + ANCHO_VEREDA + 0.4)
            edif.append({"x": round(x + frente / 2, 2), "y_in": y_in, "frente": round(frente, 2), "fondo": round(fondo, 2),
                         "lado": lado, "pisos": int(rng.integers(2, 6)), "tipo": estilos[k % len(estilos)]})
            x += frente + 0.3; k += 1
    e["edificios"] = edif
    e["arboles"] = [[round(float(x), 2), s * 5.4] for s in (1, -1) for x in np.arange(x0 + 7, x1 - 3, 9.0)
                    if all(abs(x - p[0]) > 1.5 for p in e["postes"])]
    e["paradero"] = [round(-0.12 * largo, 2), 6.1]
    e["base"] = [round(x0 + 2.5, 2), -1.75, 0.0]
    return e


# =============================================================== escritura del .wbt
def _mirar(pos, obj):
    """Orientación (eje-ángulo) de un Viewpoint ubicado en `pos` que mira hacia `obj`."""
    d = np.array(obj, float) - np.array(pos, float); d /= np.linalg.norm(d)
    yaw, pitch = math.atan2(d[1], d[0]), -math.asin(d[2])
    cz, sz, cy, sy = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return f"{ax[0]:.4f} {ax[1]:.4f} {ax[2]:.4f} {ang:.4f}"


def wbt(e):
    L, xm = e["largo"], 0.0
    s = []
    a = s.append
    a("#VRML_SIM R2025a utf8\n# Generado por herramientas/generar_mundo.py - NO editar a mano (regenerar).\n")
    for p in ["objects/backgrounds/protos/TexturedBackground.proto", "objects/backgrounds/protos/TexturedBackgroundLight.proto",
              "objects/floors/protos/RectangleArena.proto", "appearances/protos/Pavement.proto",
              "appearances/protos/Grass.proto", "robots/adept/pioneer3/protos/Pioneer3dx.proto",
              "vehicles/protos/toyota/ToyotaPriusSimple.proto", "vehicles/protos/tesla/TeslaModel3Simple.proto",
              "vehicles/protos/citroen/CitroenCZeroSimple.proto", "objects/traffic/protos/TrafficCone.proto",
              "humans/pedestrian/protos/Pedestrian.proto", "objects/buildings/protos/SimpleBuilding.proto",
              "objects/trees/protos/SimpleTree.proto", "objects/street_furniture/protos/BusStop.proto",
              "objects/traffic/protos/PedestrianCrossing.proto"]:
        a(f'EXTERNPROTO "{W3}/{p}"')
    a(f'''
WorldInfo {{
  info [ "Robot móvil autónomo para la inspección visual de pavimentos urbanos" "Robótica Avanzada 2026-2 - Universidad Continental" ]
  title "Inspector de pavimentos - Avenida urbana (Huancayo)"
  basicTimeStep 32
}}
Viewpoint {{
  orientation {_mirar((e['x_min'] - 6, 9.0, 7.5), (e['x_min'] + 12, -2.5, 0.0))}
  position {e['x_min'] - 6:.1f} 9 7.5
  follow "inspector"
  followType "Tracking Shot"
}}
TexturedBackground {{ texture "noon_cloudy_countryside" }}
TexturedBackgroundLight {{ texture "noon_cloudy_countryside" castShadows FALSE }}
RectangleArena {{
  name "terreno"
  floorSize {L + 20:.1f} 40
  floorTileSize 4 4
  floorAppearance Grass {{ }}
  wallHeight 0.001
}}
DEF CALZADA Solid {{
  translation 0 0 0.003
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColorMap ImageTexture {{ url [ "textures/via_tramo.jpg" ] filtering 4 }}
        roughness 0.95 metalness 0
        textureTransform TextureTransform {{ scale {L / TRAMO_TEX:.3f} 1 }}
      }}
      geometry Plane {{ size {L:.2f} {ANCHO_CALZADA} }}
    }}
  ]
  name "calzada"
  locked TRUE
}}''')
    for lado in (1, -1):
        yc = lado * (ANCHO_CALZADA / 2 + ANCHO_VEREDA / 2)
        a(f'''Solid {{
  translation 0 {yc:.3f} {ALTO_VEREDA / 2:.3f}
  children [ Shape {{ appearance Pavement {{ type "tiles" textureTransform TextureTransform {{ scale {L / 2:.1f} 1.25 }} }}
    geometry Box {{ size {L + 4:.2f} {ANCHO_VEREDA} {ALTO_VEREDA} }} }} ]
  name "vereda_{'norte' if lado > 0 else 'sur'}"
  boundingObject Box {{ size {L + 4:.2f} {ANCHO_VEREDA} {ALTO_VEREDA} }}
  locked TRUE
}}''')
    a(f'''PedestrianCrossing {{
  translation {e['cruce']} 0 0.004
  rotation 0 0 1 1.5708
  size {ANCHO_CALZADA} 3
  enableBoundingObject FALSE
}}''')
    # daños
    for d in e["danos"]:
        t = d["tam_placa_m"]
        a(f'''DEF DANO_{d['id']:02d} Pose {{
  translation {d['x']} {d['y']} 0.0045
  rotation 0 0 1 {d['yaw']}
  children [ Shape {{ appearance PBRAppearance {{ baseColorMap ImageTexture {{ url [ "textures/{e['carpeta_danos']}/dano_{d['id']:02d}.png" ] filtering 4 }} roughness 1 metalness 0 }}
    geometry Plane {{ size {t} {t} }} castShadows FALSE }} ]
}}''')
    # postes
    for i, (x, y) in enumerate(e["postes"], 1):
        brazo = -0.9 if y > 0 else 0.9
        a(f'''Solid {{
  translation {x} {y} 0
  children [
    Pose {{ translation 0 0 2.0 children [ Shape {{ appearance DEF METAL PBRAppearance {{ baseColor 0.42 0.45 0.48 roughness 0.35 metalness 0.7 }} geometry Cylinder {{ height 4 radius {RADIO_POSTE} }} }} ] }}
    Pose {{ translation 0 {brazo / 2:.2f} 3.95 rotation 1 0 0 1.5708 children [ Shape {{ appearance USE METAL geometry Cylinder {{ height {abs(brazo):.2f} radius 0.04 }} }} ] }}
    Pose {{ translation 0 {brazo:.2f} 3.9 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.95 0.95 0.85 emissiveColor 0.4 0.4 0.3 }} geometry Box {{ size 0.25 0.5 0.1 }} }} ] }}
  ]
  name "poste_{i}"
  boundingObject Pose {{ translation 0 0 2.0 children [ Cylinder {{ height 4 radius {RADIO_POSTE} }} ] }}
  locked TRUE
}}''')
    for i, au in enumerate(e["autos"], 1):
        col = f"\n  color {au['color']}" if au["color"] else ""
        a(f'''{au['proto']} {{
  translation {au['x']} {au['y']} 0.4
  rotation 0 0 1 {au['yaw']:.5f}
  name "auto_{i}"{col}
}}''')
    for i, (x, y) in enumerate(e["conos"], 1):
        a(f'TrafficCone {{ translation {x} {y} 0.003 name "cono_{i}" }}')
    for p in e["peatones"]:
        x, y = [float(v) for v in p["tray"].split(",")[0].split()]
        a(f'''Pedestrian {{
  translation {x} {y} 1.27
  name "{p['nombre']}"
  controllerArgs [ "--trajectory={p['tray']}" "--speed={p['vel']}" ]
  shirtColor {p['color']}
}}''')
    # Solo se dibuja la fila de edificios del lado SUR (al frente de la vista); la fila norte
    # tapaba la avenida. Las veredas, árboles, postes y peatones de ambos lados se mantienen.
    for i, b in enumerate([b for b in e["edificios"] if b["lado"] == LADO_EDIFICIOS], 1):
        x, y_in, fr, fo, lado = b["x"], b["y_in"], b["frente"], b["fondo"], b["lado"]
        y_out = y_in + lado * fo
        yc = (y_in + y_out) / 2
        hx, hy = fr / 2, fo / 2
        a(f'''SimpleBuilding {{
  translation {x} {yc:.2f} 0
  name "edificio_{i}"
  floorHeight 3
  floorNumber {b['pisos']}
  corners [ {hx:.2f} {hy:.2f}, {hx:.2f} {-hy:.2f}, {-hx:.2f} {-hy:.2f}, {-hx:.2f} {hy:.2f} ]
  wallType "{b['tipo']}"
  roofShape "flat roof"
}}''')
    for i, (x, y) in enumerate(e["arboles"], 1):
        a(f'SimpleTree {{ translation {x} {y} {ALTO_VEREDA} name "arbol_{i}" type "hackberry tree" height 4.5 radius 1.6 enableBoundingObject FALSE }}')
    px, py = e["paradero"]
    # el paradero mide ~2.7 m de fondo (eje x local): girado 90° queda dentro de la vereda
    a(f'BusStop {{ translation {px} {py} {ALTO_VEREDA} rotation 0 0 1 1.5708 scale 0.8 name "paradero" }}')
    bx, by, bth = e["base"]
    a(f'''DEF INSPECTOR Pioneer3dx {{
  translation {bx} {by} 0.0975
  rotation 0 0 1 {bth}
  name "inspector"
  controller "inspector"
  controllerArgs [ "--mundo={e['nombre']}" ]
  extensionSlot [
    Pose {{ translation -0.05 0 0.48 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.15 0.15 0.15 metalness 0.5 }} geometry Cylinder {{ height 0.8 radius 0.015 }} }} ] }}
    Pose {{ translation 0.035 0 0.87 rotation 0 1 0 1.5708 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.15 0.15 0.15 metalness 0.5 }} geometry Cylinder {{ height 0.17 radius 0.012 }} }} ] }}
    Camera {{ translation 0.12 0 0.85 rotation 0 1 0 0.9 name "camara_piso" fieldOfView 1.3 width 640 height 480 }}
    Camera {{ translation 0.2 0 0.45 rotation 0 1 0 0.12 name "camara_frontal" fieldOfView 1.1 width 640 height 480 }}
    Lidar {{ translation 0.12 0 0.2 name "lidar" horizontalResolution 720 fieldOfView 6.2832 numberOfLayers 1 near 0.05 minRange 0.3 maxRange 12 noise 0.003 }}
    InertialUnit {{ name "imu" noise 0.002 }}
    Gyro {{ name "giroscopio" }}
    GPS {{ name "gps" }}
  ]
}}''')
    return "\n".join(s) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--largo", type=float, default=100.0)
    ap.add_argument("--semilla", type=int, default=11)
    ap.add_argument("--nombre", default="via_huancayo", help="via_huancayo (misión) | via_entrenamiento (dataset)")
    args = ap.parse_args()
    sufijo = "" if args.nombre == "via_huancayo" else "_" + args.nombre.replace("via_", "")
    global DAN
    DAN = os.path.join(TEX, "danos" + sufijo)
    rng = np.random.default_rng(args.semilla)
    os.makedirs(DAN, exist_ok=True); os.makedirs(os.path.join(RAIZ, "datos"), exist_ok=True)
    for f in os.listdir(DAN):
        os.remove(os.path.join(DAN, f))
    textura_calzada(rng)
    e = escena(args.largo, rng)
    e["nombre"] = args.nombre
    e["carpeta_danos"] = os.path.basename(DAN)
    verdad = []
    for d in e["danos"]:
        img, medida = placa_dano(d["clase"], d["tam_placa_m"], rng)
        cv2.imwrite(os.path.join(DAN, f"dano_{d['id']:02d}.png"), img)
        verdad.append({**d, **medida})
    with open(os.path.join(RAIZ, "datos", f"danos_verdad{sufijo}.json"), "w", encoding="utf-8") as f:
        json.dump({"descripcion": "Verdad de terreno de los daños (coordenadas del mundo, m)", "danos": verdad},
                  f, indent=2, ensure_ascii=False)
    mapa = {k: e[k] for k in ("largo", "x_min", "x_max", "ancho_calzada", "postes", "base")}
    mapa["autos"] = [a["caja"] for a in e["autos"]]
    mapa["radio_poste"] = RADIO_POSTE
    mapa["carpeta_danos"] = e["carpeta_danos"]
    with open(os.path.join(RAIZ, "datos", f"mundo{sufijo}.json"), "w", encoding="utf-8") as f:
        json.dump(mapa, f, indent=2)
    with open(os.path.join(RAIZ, "worlds", f"{args.nombre}.wbt"), "w", encoding="utf-8") as f:
        f.write(wbt(e))
    print(f"Avenida de {args.largo:.0f} m: {len(verdad)} daños, {len(e['postes'])} postes, "
          f"{sum(b['lado'] == LADO_EDIFICIOS for b in e['edificios'])} edificios, {len(e['conos'])} conos, {len(e['peatones'])} peatones.")


if __name__ == "__main__":
    main()
