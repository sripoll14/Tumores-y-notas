# Desafío 1 · Clasificación de histología colorrectal

Clasificación binaria **TUMOR / NO TUMOR** de 5.000 imágenes de 150×150 píxeles de 8 tipos de tejido
(dataset *Colorectal histology*, Kather et al., 2016). Solo el 12,5 % de las imágenes son tumorales,
así que la métrica principal es el **ROC-AUC**, acompañado del **F1 de la clase TUMOR**.

![Ejemplos de las 8 clases de tejido](imagenes/portada_mosaico.png)

## Metodología

- Validación cruzada **estratificada de 10 pliegues**, con las mismas particiones (`random_state=42`)
  y una semilla fija por pliegue en todos los experimentos.
- Comparación entre modelos con el **test de Wilcoxon** sobre los 10 valores emparejados.
- Cada experimento cambia **un único factor** respecto al mejor modelo anterior.

## Experimentos

| Experimento | Cambio | AUC | F1 TUMOR |
|---|---|---|---|
| Baseline | LeNet-5, sigmoide, SGD | 0,892 | 0,53 |
| A1 | Sigmoide → ReLU | 0,950 | 0,69 |
| A2 | CNN de 3 bloques + GlobalAveragePooling (20× menos parámetros) | 0,971 | 0,66 |
| A3 | + BatchNormalization y Dropout | 0,985 | 0,60 |
| B1 | SGD → Adam | 0,993 | 0,80 |
| B2 / B3 | AdamW / RMSprop | 0,993 / 0,990 | 0,80 / 0,82 |
| C1 / C2 | Aumento de datos fuerte / suave | 0,991 / 0,992 | 0,69 / 0,79 |
| **D1 (final)** | **B1 sin pesos de clase** | **0,993** | **0,90** |

El modelo final gana al baseline en los 10 pliegues (Wilcoxon: W = 55, p = 0,00098).

![Evolución del AUC](imagenes/fig_evolucion_auc.png)

## Análisis de errores y explicabilidad

Con las predicciones *out-of-fold* (cada imagen predicha por un modelo que no la vio), el modelo final
detecta 569 de 625 tumores con 72 falsas alarmas. Las falsas alarmas más seguras son de estroma complejo, y
**Grad-CAM** muestra que la red se fija en la textura de un tejido denso y celular, no en núcleos concretos.

![Grad-CAM](imagenes/fig_gradcam_d1.png)

## Ficheros

| Fichero | Contenido |
|---|---|
| `Colorectal_histology_LeNet5_notebook.ipynb` | Notebook con todos los experimentos, comentado |
| `resultados_cv.json` | AUC, accuracy y F1 de TUMOR por pliegue de cada experimento |
| `oof_D1_A3_adam_sin_pesos.npy`, `oof_B1_A3_adam.npy` | Probabilidad de TUMOR de cada imagen (out-of-fold) |
| `y_binaria.npy` | Etiquetas binarias de las 5.000 imágenes |
| `imagenes/` | Figuras de la memoria |

Los modelos reentrenados para Grad-CAM (`modelo_D1_pliegue*.keras`) no se suben: se generan con la
celda correspondiente del notebook.

Más detalle en el apartado «Desafío 1» de la [memoria](../memoria.pdf).
