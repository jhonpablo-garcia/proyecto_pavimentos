"""
Calcula el PCI (ASTM D6433) a partir del reporte de una misión ya terminada, sin volver a
ejecutar la simulación.

Uso (desde la carpeta del proyecto):   python herramientas/calcular_pci.py
Lee:    controllers/inspector/salidas/inspeccion/reporte_inspeccion.json
Escribe controllers/inspector/salidas/pci/: reporte_pci.html, pci.png, pci.json, pci_unidades.csv
"""
import json, os, sys, webbrowser
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "controllers", "inspector"))
from pci import calculo_pci

S = os.path.join(RAIZ, "controllers", "inspector", "salidas")
rep = json.load(open(os.path.join(S, "inspeccion", "reporte_inspeccion.json"), encoding="utf-8"))
mundo = json.load(open(os.path.join(RAIZ, "datos", "mundo.json"), encoding="utf-8"))
res = calculo_pci.generar(rep["detecciones"], mundo, os.path.join(S, "pci"))
calculo_pci.imprimir(res)
html = os.path.join(S, "pci", "reporte_pci.html")
print("Reporte:", html)
if "--no-abrir" not in sys.argv:
    webbrowser.open("file:///" + html.replace("\\", "/"))
