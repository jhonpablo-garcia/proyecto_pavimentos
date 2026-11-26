"""
Planificador A* sobre la grilla de ocupación (vecindad de 8 celdas).

    f(n) = g(n) + h(n)
    g(n): costo acumulado = Σ (longitud del paso × costo de la celda)
    h(n): heurística octil (admisible en grillas de 8 vecinos)
          h = (Δmax − Δmin) + √2·Δmin

Después se suaviza la ruta eliminando puntos intermedios cuando existe línea de vista
libre (Bresenham) entre puntos no consecutivos.
"""
import heapq, math
import numpy as np

VECINOS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
           (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


def _h(a, b):
    df, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (max(df, dc) - min(df, dc)) + math.sqrt(2) * min(df, dc)


def _celda_libre_cercana(bloq, celda, radio=15):
    if not bloq[celda]:
        return celda
    f0, c0 = celda
    for r in range(1, radio):
        for df in range(-r, r + 1):
            for dc in range(-r, r + 1):
                f, c = f0 + df, c0 + dc
                if 0 <= f < bloq.shape[0] and 0 <= c < bloq.shape[1] and not bloq[f, c]:
                    return (f, c)
    return celda


def astar(bloqueado, costo, inicio, meta, extra_bloqueo=None):
    """Devuelve la lista de celdas (fila, col) de inicio a meta, o None si no hay ruta."""
    bloq = bloqueado if extra_bloqueo is None else (bloqueado | extra_bloqueo)
    inicio = _celda_libre_cercana(bloq, inicio)   # el robot puede arrancar dentro del margen inflado
    meta = _celda_libre_cercana(bloq, meta)
    ny, nx = bloq.shape
    g = {inicio: 0.0}; padre = {inicio: None}
    abierta = [(_h(inicio, meta), 0.0, inicio)]
    cerrada = set()
    while abierta:
        _, gc, actual = heapq.heappop(abierta)
        if actual in cerrada:
            continue
        if actual == meta:
            ruta = []
            while actual is not None:
                ruta.append(actual); actual = padre[actual]
            return ruta[::-1]
        cerrada.add(actual)
        for df, dc, paso in VECINOS:
            f, c = actual[0] + df, actual[1] + dc
            if not (0 <= f < ny and 0 <= c < nx) or bloq[f, c] or (f, c) in cerrada:
                continue
            ng = gc + paso * costo[f, c]
            if ng < g.get((f, c), float("inf")):
                g[(f, c)] = ng; padre[(f, c)] = actual
                heapq.heappush(abierta, (ng + _h((f, c), meta), ng, (f, c)))
    return None


def _linea_libre(bloq, a, b):
    f0, c0 = a; f1, c1 = b
    n = int(max(abs(f1 - f0), abs(c1 - c0))) + 1
    for t in np.linspace(0, 1, n):
        if bloq[int(round(f0 + t * (f1 - f0))), int(round(c0 + t * (c1 - c0)))]:
            return False
    return True


def suavizar(bloqueado, celdas):
    if not celdas or len(celdas) < 3:
        return celdas
    out = [celdas[0]]; i = 0
    while i < len(celdas) - 1:
        j = len(celdas) - 1
        while j > i + 1 and not _linea_libre(bloqueado, celdas[i], celdas[j]):
            j -= 1
        out.append(celdas[j]); i = j
    return out


def densificar(puntos, paso=0.1):
    """Inserta puntos cada `paso` m entre vértices (para el seguidor y la verificación)."""
    if len(puntos) < 2:
        return list(puntos)
    out = []
    for (x1, y1), (x2, y2) in zip(puntos[:-1], puntos[1:]):
        n = max(1, int(math.hypot(x2 - x1, y2 - y1) / paso))
        out += [(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n) for k in range(n)]
    out.append(puntos[-1])
    return out
