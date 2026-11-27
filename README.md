# Hackathon IA PUCP 2026: el clima de los Andes, valle por valle

> Convertimos un pronóstico global borroso de **27 km** (GFS) en mapas de **3 km** de humedad, temperatura y viento para la **Cordillera Blanca** (Huaraz y el Callejón de Huaylas), usando una red neuronal que aprende del relieve.

**Equipo:** `<nombre exacto del equipo, igual que en el formulario y en Kaggle>`
**Video pitch:** `<link público del video>`
**Producto:** `<link al aplicativo desplegado, o ver la sección "Cómo ejecutar el producto">`

## Integrantes

| Nombre | Rol |
|---|---|
| `<nombre>` | `<modelo / producto / pitch y documentación>` |
| `<nombre>` | `<...>` |

---

## 1. El problema

En los Andes el clima cambia cada pocos kilómetros: puede haber más de 30 °C de diferencia, a la misma hora, entre un valle de la costa y un nevado.

| | Pronóstico global (GFS) | Modelo físico regional (WRF) |
|---|---|---|
| Resolución | ~27 km por celda | 3 km por celda |
| Ventaja | Gratis, se actualiza cada 6 horas | Ve el relieve real de la montaña |
| Problema | Da una sola cifra para un valle, una puna y un nevado | Horas de cómputo y requiere especialistas |

**Nuestra pregunta:** ¿puede una IA dar el detalle de 3 km en una fracción de segundo?

## 2. Qué hace el modelo

No predice el clima desde cero: **afina un pronóstico que ya existe** (*downscaling*).

| | Tamaño | Contenido |
|---|---|---|
| **Entrada** | 17 × 13 celdas | GFS en 3 horas seguidas (t-2, t-1 y t), 4 variables |
| **Relieve** | 70 × 35 celdas | Altura del terreno y rasgos derivados (pendiente, orientación, relieve local) |
| **Salida** | 70 × 35 celdas | Las 4 variables en la hora t, a 3 km |

Las 4 variables son **RH** (humedad relativa, %), **T** (temperatura, K), **U** (viento este-oeste, m/s) y **V** (viento norte-sur, m/s).

### Cómo lo resolvimos

1. **Predecimos la anomalía.** En vez de predecir el valor directo, la red aprende cuánto se aleja el WRF de su promedio histórico (climatología). Esto fue lo que más mejoró el resultado.
2. **Usamos el relieve.** Además de la altura, calculamos pendiente, orientación de la ladera y relieve local (valle o cresta) desde el mismo DEM oficial.
3. **La red ve más lejos.** Usamos convoluciones dilatadas para ampliar el campo de visión sin agregar parámetros.
4. **La pérdida imita la métrica.** El error se divide entre los valores de referencia de la métrica, así las 4 variables pesan igual.

El modelo final es una red convolucional pequeña y muy liviana. Se entrena en minutos, incluso sin GPU.

## 3. Resultados

La métrica es el **skill score** de la competencia: `1 - promedio(RMSE ÷ RMSE de la climatología)` para RH, T, U y V. Mayor es mejor, 0 es igual que la climatología y 1 es perfecto.

Los scores de abajo son de **nuestra validación** (17 al 30 de junio de 2024, horas múltiplos de 3), con un corte en el tiempo y no aleatorio. Sirven para comparar nuestros modelos entre sí, no son el score del leaderboard.

| Versión | Qué cambió | Score val. | RMSE (RH, T, U, V) |
|---|---|---|---|
| Climatología | Promedio histórico | 0.149 | 16.86, 2.03, 2.25, 1.91 |
| GFS suavizado | Estirar el GFS a 70×35 | -0.136 | 15.19, 3.67, 2.49, 2.59 |
| Regla simple | Climatología + anomalía del GFS | 0.312 | 11.98, 1.30, 2.04, 1.85 |
| v1 | Red de 4 capas, 25 épocas | 0.370 | 11.05, 1.07, 1.94, 1.75 |
| v2 | 60 épocas + learning rate decreciente | 0.370 | 11.51, 1.05, 1.94, 1.74 |
| v3 | + pendiente, orientación y relieve local | 0.378 | 11.40, 1.04, 1.90, 1.72 |
| **v4** | **+ convoluciones dilatadas** | **0.405** | **11.08, 0.99, 1.81, 1.65** |

**Score en Kaggle (leaderboard privado):** `<completar al cierre>`

**Aprendizajes**
- Estirar el GFS no sirve: sale peor que el promedio histórico.
- Entrenar más épocas no ayudó; sí ayudó que la red viera más lejos.
- El viento (U, V) sigue siendo la variable más difícil.

## 4. Estructura del repositorio

> Ajusta esta sección a las carpetas reales de tu repo (la plantilla oficial trae `train/`, `models/` y `app/`).

```
.
├── README.md                  # este archivo
├── REPORTE_PRODUCTO.md        # reporte del producto (plantilla oficial)
├── requirements.txt           # dependencias
├── notebook.ipynb             # notebook reproducible: entrena y genera submission.csv
├── models/
│   └── modelo_v4_final.pt     # pesos del modelo final
├── app/                       # código del producto
└── gfs_forecast.py            # descarga el GFS actual en el formato del modelo (plantilla oficial)
```

## 5. Cómo reproducir el modelo

**Requisitos:** Python 3.10 a 3.12 recomendado (PyTorch puede no tener versión para Python muy recientes).

```bash
git clone <url-de-este-repositorio>
cd <carpeta>
pip install -r requirements.txt
```

1. **Configura tus credenciales de Kaggle** sin escribirlas en el código. Usa `kagglehub.login()` o una variable de entorno de tu sistema. **No subas tu token a GitHub.**
2. Abre `notebook.ipynb` y ejecútalo **de arriba hacia abajo**. La data oficial se descarga sola con `kagglehub`.
3. Al final se genera `submission.csv` (646,800 filas) y los pesos del modelo.

**Importante:**
- Se entrena **solo con la data oficial de la competencia**.
- La data **no se redistribuye**: no la subas al repositorio (por eso `data/` y los `.npz` están en `.gitignore`).
- Fijamos las semillas (`torch.manual_seed(0)`, `np.random.seed(0)`) para que los resultados sean comparables.

### `requirements.txt` sugerido

```
numpy
scipy
pandas
matplotlib
torch
kagglehub
```

## 6. El producto

> Completa esta sección cuando el equipo defina el producto. La guía de la competencia pide que el README explique qué hace y para quién.

**Para quién es:** `<usuario concreto, por ejemplo: agricultores de Huaraz>`
**Qué decisión le ayuda a tomar:** `<decisión real, por ejemplo: proteger o no el cultivo esta noche>`
**Cómo usa nuestro modelo:** el producto descarga el pronóstico GFS actual (con `gfs_forecast.py`), lo pasa por **el mismo modelo** del Kaggle (`modelo_v4_final.pt`) y muestra el resultado a 3 km.

### Cómo ejecutar el producto

```bash
cd app
pip install -r requirements.txt
<comando para ejecutarlo>
```

**Notas para quien lo use:**
- Las horas de la data están en **UTC**. Hora de Perú = UTC − 5.
- Los mapas son una **estimación** que imita al modelo físico WRF; no incorporan observaciones de estaciones reales ni corrección de sesgo.
- Si Open-Meteo falla, el producto usa la última descarga guardada en caché.

## 7. Datos y créditos

- **Objetivo (WRF):** simulaciones del modelo WRF v4.5 del proyecto AIRE-ANDINO (PUCP), dominio de 3 km sobre la Cordillera Blanca.
- **Entrada (GFS):** pronóstico GFS de NOAA, obtenido mediante Open-Meteo.
- **Relieve:** SRTM de NASA (30 m), promediado a la grilla de 3 km.
- La data se usa solo para esta competencia y con fines académicos no comerciales.

**Referencia:** Carhuancho, C., Villanueva, E., Yarleque, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

Organizan: Developer Student Club PUCP y Grupo de Inteligencia Artificial PUCP.
