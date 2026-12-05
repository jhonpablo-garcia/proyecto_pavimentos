# Robot inspector de pavimentos (Webots R2025a)

**Proyecto final — Robótica Avanzada 2026-2, Universidad Continental**
Autor: Jhon Freddy Pablo García · Repositorio: https://github.com/jhonpablo-garcia/proyecto_pavimentos

Robot móvil autónomo (Pioneer 3-DX) que recorre una avenida urbana de 100 m, detecta fisuras y
baches con visión computacional y Deep Learning, se localiza con un EKF propio (encoders + IMU +
LiDAR) y planifica su ruta con A* evitando obstáculos estáticos y dinámicos.

> Estado: **Etapas 1–5** — avenida urbana de 100 m, navegación autónoma (EKF + A*), detección de daños con
> CNN propia, seguridad con YOLOv8n y reporte final con mapa de daños.

## Instalación rápida
```
git clone https://github.com/jhonpablo-garcia/proyecto_pavimentos.git
cd proyecto_pavimentos
pip install -r requirements.txt
```
Luego abrir `worlds/via_huancayo.wbt` en Webots R2025a (Tools → Preferences → Python command: ruta de Python 3.12).

## Requisitos
- Webots **R2025a**
- Python **3.12** (64 bits): `pip install -r requirements.txt`

## Ejecutar la misión
1. Abrir `worlds/via_huancayo.wbt` en Webots y pulsar Play (o ⏩ para ir más rápido).
2. Se abren dos ventanas: cámara de piso (vista cenital + CNN) y cámara frontal (YOLO).
3. Al terminar (`[inspeccion] ...` en la consola) los resultados quedan en `controllers/inspector/salidas/`:
   - `inspeccion/mapa_danos.jpg`, `danos_detectados.csv`, `reporte_inspeccion.json`, `indice_condicion.csv`
   - `navegacion/navegacion.csv` -> `python herramientas/graficar_navegacion.py`

El modo del controlador se elige en `controllers/inspector/config.py` (`MODO`):
`prueba_sensores`, `navegacion`, `captura_dataset` (usar con `worlds/via_entrenamiento.wbt`) o `mision`.

## Entrenar la CNN
- Local: `python entrenamiento/entrenar_cnn.py --epocas 25`
- Google Colab (GPU): `entrenamiento/entrenar_cnn_colab.ipynb` (subir `dataset.zip` y `entrenar_cnn.py`)

## Estructura
```
worlds/via_huancayo.wbt                 avenida de la misión (100 m)
worlds/via_entrenamiento.wbt            avenida con otros daños para capturar el dataset
worlds/textures/                        calzada y placas de daños
datos/mundo.json                        mapa conocido por el robot
datos/danos_verdad.json                 verdad de terreno de los 30 daños
controllers/inspector/
    inspector.py                        punto de entrada (Webots)
    config.py                           parámetros y mapa conocido
    plataforma/                         modelo cinemático y odometría
    percepcion/                         sensores y procesamiento del LiDAR
    localizacion/ekf.py                 filtro de Kalman extendido
    planificacion/                      mapa de ocupación, A*, Pure Pursuit
    mision/                             máquina de estados de la misión
    utilidades/                         registro CSV/JSON
    vision/                             IPM, pipeline OpenCV, CNN (ONNX), YOLO (ONNX), detector de daños
    modelos/                            cnn_pavimento.onnx, yolov8n_personas.onnx
dataset/                                parches etiquetados automáticamente (mundo de entrenamiento)
entrenamiento/                          script y cuaderno de entrenamiento + resultados
herramientas/generar_mundo.py           genera el mundo (python herramientas/generar_mundo.py --largo 100)
herramientas/graficar_navegacion.py     gráficas y métricas de la navegación
```

## Nota sobre el GPS
El GPS se usa **solo** como verdad de terreno para medir el error de localización.
El robot navega exclusivamente con su estimación del EKF.

## Informe y video
- Informe técnico (IEEE): informe/Informe_Final_Robot_Inspector_PCI.pdf
- Video demostrativo: informe/ROB_AV_PCI.mp4
