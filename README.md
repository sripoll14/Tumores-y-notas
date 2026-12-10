# Tumores y notas: dos problemas, una forma de pensar

Prácticas de la asignatura **Desafíos de Programación** (Ingeniería Informática, Universidad de Alicante).
Dos problemas de aprendizaje profundo resueltos con **TensorFlow/Keras**, con la misma metodología:
partir de un modelo base, cambiar un único factor en cada experimento, evaluar con
**validación cruzada de 10 pliegues** y comprobar las mejoras con el **test de Wilcoxon**.

| | Desafío 1 | Desafío 2 |
|---|---|---|
| **Problema** | Clasificación de histología colorrectal: TUMOR / NO TUMOR | Predecir la nota (0–3) de una evaluación por pares a partir del comentario |
| **Tipo** | Clasificación binaria de imágenes (desbalanceada, 12,5 % tumores) | Regresión sobre texto en castellano |
| **Modelo final** | CNN de 3 bloques + BatchNormalization + Dropout, Adam, sin pesos de clase | Bag-of-Words TF-IDF con unigramas y bigramas + red densa |
| **Resultado** | AUC 0,993 (baseline LeNet-5: 0,892) | MAE 0,314 / 0,216 (actividad 1 / 2) |
| **Explicabilidad** | Grad-CAM | LIME |

## Estructura del repositorio

```
desafios-programacion/
├── README.md
├── memoria.pdf                  # Memoria técnica completa de los dos desafíos
├── desafios_programacion.py     # Código de los dos desafíos en un único fichero (versión entregada)
├── requirements.txt
├── desafio1/                    # Histología colorrectal (imágenes)
│   ├── README.md
│   ├── Colorectal_histology_LeNet5_notebook.ipynb
│   ├── resultados_cv.json       # AUC, accuracy y F1 de cada experimento y pliegue
│   ├── oof_*.npy, y_binaria.npy # Predicciones out-of-fold del modelo final
│   └── imagenes/                # Figuras de la memoria
└── desafio2/                    # Evaluación por pares (texto)
    ├── README.md
    ├── peer_assessment_d2.ipynb
    ├── resultados_cv_d2.json    # MAE y RMSE de cada experimento, actividad y pliegue
    ├── d2_oof_*.npy             # Predicciones out-of-fold de cada modelo
    └── imagenes/                # Figuras de la memoria
```

Cada carpeta tiene su propio README con los experimentos y los resultados.

## Cómo ejecutarlo

Desarrollado en Windows con **WSL2 (Ubuntu)**, **Python 3.13**, **TensorFlow 2.20** y una GPU NVIDIA
RTX 3050 Ti (unos 1,75 GB de memoria útil). También funciona en CPU, aunque mucho más despacio.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Después abre el notebook del desafío que quieras (VS Code o Jupyter) y sigue la guía
**«Cómo usar este notebook»** de su primera celda: indica en qué orden ejecutar las celdas.
No uses *Run All*: los experimentos completos tardan horas.

Los resultados ya están guardados en los `.json` y los `.npy`, así que las tablas, los tests de
Wilcoxon y la mayoría de las figuras se pueden reproducir **sin volver a entrenar**.

## Datos

Los conjuntos de datos no se incluyen en el repositorio, porque el código los descarga solo:

- **Desafío 1:** `colorectal_histology` de [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/colorectal_histology)
  (Kather et al., 2016).
- **Desafío 2:** `dcadep_melt_grades.csv.gz`, publicado por el profesor de la asignatura
  (Rico-Juan et al., 2018). La primera ejecución lo descarga y guarda una copia local.

## Uso de IA generativa

En este trabajo se ha usado Claude (Anthropic) como asistente. El apartado
«Ética y uso de IA generativa» de la memoria detalla para qué se usó y qué partes hice yo.

## Autora

Sandra Hernández Ripoll · Universidad de Alicante
