# Desafío 2 · Detección de incoherencias en evaluación por pares

En una evaluación por pares, cada estudiante puntúa de 0 a 3 las secciones del trabajo de un compañero y
deja un comentario. El objetivo es **predecir esa nota solo con el texto del comentario**. Si la nota
puesta y la predicha no encajan, la evaluación puede ser incoherente y conviene revisarla.

Es un problema de **regresión** (hay notas como 2,5, medias de varios criterios), evaluado con **MAE** y
**RMSE** y por separado en las dos actividades del dataset (9.500 y 13.384 sugerencias).

![Palabras más frecuentes](imagenes/fig_d2_portada_nube.png)

## Metodología

- Preprocesado con NLTK: minúsculas, tokenización, stopwords en castellano **conservando negaciones y
  cuantificadores** («no», «sin», «más», «poco»…) y *stemming* Snowball.
- Validación cruzada de 10 pliegues estratificada por el valor redondeado, con las mismas particiones en
  todos los modelos. El vocabulario y los pesos TF-IDF se calculan solo con el entrenamiento de cada pliegue.
- Referencias triviales: predecir siempre la mediana (mejor MAE) o la media (mejor RMSE).
- Comparación entre modelos con el **test de Wilcoxon**.

## Resultados (MAE / RMSE)

| Modelo | Actividad 1 | Actividad 2 |
|---|---|---|
| Referencia: siempre la mediana | 0,446 / 0,897 | 0,311 / 0,613 |
| Referencia: siempre la media | 0,618 / 0,779 | 0,390 / 0,528 |
| M1 · Bag-of-Words TF-IDF + red densa | 0,317 / 0,602 | 0,216 / 0,394 |
| M2 · Embedding + LSTM | 0,333 / 0,602 | 0,224 / 0,407 |
| E1 · M1 con pérdida MSE | 0,403 / 0,577 | 0,254 / 0,380 |
| E2 · M1 sin negaciones | 0,326 / 0,615 | 0,222 / 0,403 |
| E3 · Embedding + Conv1D | 0,345 / 0,598 | 0,231 / 0,406 |
| **E4 · M1 con bigramas (final)** | **0,314 / 0,587** | **0,216 / 0,380** |

Los bigramas mejoran el RMSE de forma significativa en las dos actividades (p = 0,0049 y p = 0,00098)
sin empeorar el MAE.

![Predicciones frente al valor real](imagenes/fig_d2_pred_vs_real.png)

## Análisis de errores y explicabilidad

Los errores más grandes son notas de 0 predichas cerca de 3: incoherencias reales («La imagen está chula»
con un 0), negaciones que la bolsa de palabras no relaciona con la palabra que niegan, y comentarios
copiados en todas las secciones de un trabajo. **LIME** muestra que el modelo se apoya en palabras con
sentido: «privado» baja la nota casi 3 puntos y «correcta» la sube.

![LIME](imagenes/fig_d2_lime.png)

## Ficheros

| Fichero | Contenido |
|---|---|
| `peer_assessment_d2.ipynb` | Notebook con todos los experimentos, comentado |
| `resultados_cv_d2.json` | MAE y RMSE por pliegue de cada modelo y actividad |
| `d2_oof_act<1\|2>_<modelo>.npy` | Predicción out-of-fold de cada sugerencia |
| `imagenes/` | Figuras de la memoria |

El dataset (`d2_dcadep_melt_grades.csv.gz`) no se sube: el notebook lo descarga la primera vez de la web
de la asignatura y guarda una copia local.

Más detalle en el apartado «Desafío 2» de la [memoria](../memoria.pdf).
