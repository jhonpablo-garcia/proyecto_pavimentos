"""
Entrenamiento de la CNN clasificadora de daños del pavimento (Etapa 4).

Clases: sano | fisura | piel_cocodrilo | bache        Entrada: parche RGB de 0.5 m (96 x 96 px)

Arquitectura "PavNet" (CNN compacta, ~100 k parámetros, pensada para correr en CPU):
    [Conv3x3 -> BatchNorm -> ReLU -> Conv3x3 -> BatchNorm -> ReLU -> MaxPool] x 4   (16, 32, 64, 128 filtros)
    -> Global Average Pooling -> Dropout(0.3) -> Lineal(128 -> 4)

Datos: dataset/<clase>/*.png capturados y etiquetados automáticamente en el MUNDO DE ENTRENAMIENTO.
Validación: los parches de algunos daños completos (id % 5 == 0) se reservan para validación, para
que el modelo no vea el mismo daño en ambos conjuntos. La prueba final se hace en la misión, en
otra avenida (mundo via_huancayo) con daños que el modelo nunca vio.

Aumento de datos: giros de 90°, espejos, brillo/contraste, ruido gaussiano y desenfoque.

Salidas (carpeta entrenamiento/resultados y controllers/inspector/modelos):
    cnn_pavimento.onnx, curvas_entrenamiento.png, matriz_confusion.png, metricas.json

Uso local:   python entrenamiento/entrenar_cnn.py --epocas 25
En Colab:    ver entrenamiento/entrenar_cnn_colab.ipynb
"""
import argparse, csv, json, os, random, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASES = ["sano", "fisura", "piel_cocodrilo", "bache"]
TAM = 96
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ datos
def cargar(carpeta):
    filas = list(csv.DictReader(open(os.path.join(carpeta, "etiquetas.csv"), encoding="utf-8")))
    X, y, grupo = [], [], []
    for f in filas:
        img = cv2.imread(os.path.join(carpeta, f["archivo"]))
        if img is None:
            continue
        X.append(cv2.resize(img, (TAM, TAM), interpolation=cv2.INTER_AREA))
        y.append(CLASES.index(f["clase"]))
        grupo.append(int(f["id_dano"]) if f["id_dano"] not in ("", "None") else -1)
    return np.array(X), np.array(y), np.array(grupo)


def dividir(y, grupo, semilla=0):
    rng = np.random.default_rng(semilla)
    val = np.zeros(len(y), bool)
    con_dano = grupo >= 0
    val[con_dano] = grupo[con_dano] % 5 == 0                 # daños completos reservados
    sanos = np.where(~con_dano)[0]
    val[rng.choice(sanos, int(0.15 * len(sanos)), replace=False)] = True
    return ~val, val


def aumentar(img, rng):
    img = np.rot90(img, rng.integers(4)).copy()
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
    img = img.astype(np.float32)
    img = img * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)          # contraste / brillo
    if rng.random() < 0.5:
        img += rng.normal(0, rng.uniform(2, 10), img.shape)             # ruido del sensor
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(img, 0, 255)


def a_tensor(lote):
    t = torch.from_numpy(np.stack(lote).astype(np.float32) / 255.0)
    return (t.permute(0, 3, 1, 2) - 0.5) / 0.25                          # BGR normalizado


# ------------------------------------------------------------------ modelo
class Bloque(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c1 = nn.Conv2d(a, b, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(b)
        self.c2 = nn.Conv2d(b, b, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(b)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        return F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)


class PavNet(nn.Module):
    def __init__(self, n=len(CLASES)):
        super().__init__()
        self.features = nn.Sequential(Bloque(3, 16), Bloque(16, 32), Bloque(32, 64), Bloque(64, 128))
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(128, n)

    def forward(self, x):
        x = self.features(x).mean((2, 3))
        return self.fc(self.drop(x))


# ------------------------------------------------------------------ métricas
def matriz(y, p, n=len(CLASES)):
    m = np.zeros((n, n), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def f1_macro(m):
    f1 = []
    for i in range(len(m)):
        tp = m[i, i]; prec = tp / max(1, m[:, i].sum()); rec = tp / max(1, m[i].sum())
        f1.append(0 if tp == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1)), f1


DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluar(modelo, X, y, lote=256):
    modelo.eval(); pred = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            pred.append(modelo(a_tensor(list(X[i:i + lote])).to(DISPOSITIVO)).argmax(1).cpu().numpy())
    p = np.concatenate(pred) if pred else np.array([], int)
    return matriz(y, p), p


def graficas(hist, m, salida):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(hist["perdida"], label="pérdida entrenamiento"); ax[0].set_xlabel("época"); ax[0].legend()
    ax[1].plot(hist["acc_ent"], label="exactitud entrenamiento"); ax[1].plot(hist["acc_val"], label="exactitud validación")
    ax[1].plot(hist["f1_val"], label="F1-macro validación"); ax[1].set_xlabel("época"); ax[1].set_ylim(0, 1.02); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(salida, "curvas_entrenamiento.png"), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    mn = m / np.maximum(1, m.sum(1, keepdims=True))
    ax.imshow(mn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(m)):
        for j in range(len(m)):
            ax.text(j, i, f"{m[i, j]}\n{100 * mn[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if mn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASES)), CLASES, rotation=30, fontsize=8); ax.set_yticks(range(len(CLASES)), CLASES, fontsize=8)
    ax.set_xlabel("predicción"); ax.set_ylabel("real"); ax.set_title("Matriz de confusión (validación)")
    fig.tight_layout(); fig.savefig(os.path.join(salida, "matriz_confusion.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(RAIZ, "dataset"))
    ap.add_argument("--epocas", type=int, default=25)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--salida", default=os.path.join(RAIZ, "entrenamiento", "resultados"))
    ap.add_argument("--modelo", default=os.path.join(RAIZ, "controllers", "inspector", "modelos", "cnn_pavimento.onnx"))
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0); rng = np.random.default_rng(0)
    os.makedirs(a.salida, exist_ok=True); os.makedirs(os.path.dirname(a.modelo), exist_ok=True)

    X, y, g = cargar(a.dataset)
    ent, val = dividir(y, g)
    print(f"Parches: {len(y)} | entrenamiento {ent.sum()} | validación {val.sum()}")
    for i, c in enumerate(CLASES):
        print(f"  {c:15s} ent={int(((y == i) & ent).sum()):5d}  val={int(((y == i) & val).sum()):5d}")
    Xe, ye, Xv, yv = X[ent], y[ent], X[val], y[val]
    conteo = np.bincount(ye, minlength=len(CLASES)).astype(float)
    peso = torch.tensor(conteo.sum() / (len(CLASES) * np.maximum(conteo, 1)), dtype=torch.float32)

    modelo = PavNet().to(DISPOSITIVO); peso = peso.to(DISPOSITIVO)
    print(f"Dispositivo: {DISPOSITIVO}")
    print(f"Parámetros entrenables: {sum(p.numel() for p in modelo.parameters()):,}")
    opt = torch.optim.AdamW(modelo.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epocas)
    hist = {"perdida": [], "acc_ent": [], "acc_val": [], "f1_val": []}
    mejor, estado = -1, None
    for ep in range(a.epocas):
        modelo.train(); orden = rng.permutation(len(ye)); perd, acc, t0 = 0, 0, time.time()
        for i in range(0, len(orden), a.lote):
            idx = orden[i:i + a.lote]
            xb = a_tensor([aumentar(Xe[j], rng) for j in idx]).to(DISPOSITIVO); yb = torch.from_numpy(ye[idx]).to(DISPOSITIVO)
            out = modelo(xb); loss = F.cross_entropy(out, yb, weight=peso, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
            perd += loss.item() * len(idx); acc += (out.argmax(1) == yb).sum().item()
        sched.step()
        m, _ = evaluar(modelo, Xv, yv); f1, _ = f1_macro(m)
        hist["perdida"].append(perd / len(ye)); hist["acc_ent"].append(acc / len(ye))
        hist["acc_val"].append(float(np.trace(m) / max(1, m.sum()))); hist["f1_val"].append(f1)
        print(f"época {ep + 1:2d}/{a.epocas}  pérdida {hist['perdida'][-1]:.3f}  exactitud ent {hist['acc_ent'][-1]:.3f}  "
              f"val {hist['acc_val'][-1]:.3f}  F1 {f1:.3f}  ({time.time() - t0:.0f} s)")
        if f1 > mejor:
            mejor, estado = f1, {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}

    modelo.load_state_dict(estado); modelo = modelo.cpu(); DISPOSITIVO_EVAL = torch.device("cpu")
    globals()["DISPOSITIVO"] = torch.device("cpu")
    m, _ = evaluar(modelo, Xv, yv); f1, f1c = f1_macro(m)
    graficas(hist, m, a.salida)
    modelo.eval()
    torch.onnx.export(modelo, torch.zeros(1, 3, TAM, TAM), a.modelo, input_names=["parche"],
                      output_names=["logits"], dynamic_axes={"parche": {0: "lote"}, "logits": {0: "lote"}},
                      opset_version=17, dynamo=False)
    met = {"exactitud_val": round(float(np.trace(m) / m.sum()), 4), "f1_macro_val": round(f1, 4),
           "f1_por_clase": dict(zip(CLASES, [round(v, 4) for v in f1c])), "matriz_confusion": m.tolist(),
           "parametros": int(sum(p.numel() for p in modelo.parameters())), "epocas": a.epocas,
           "n_entrenamiento": int(ent.sum()), "n_validacion": int(val.sum()), "clases": CLASES, "entrada_px": TAM}
    json.dump(met, open(os.path.join(a.salida, "metricas.json"), "w"), indent=2)
    print(json.dumps(met, indent=2))
    print("Modelo exportado a", a.modelo)


if __name__ == "__main__":
    main()
