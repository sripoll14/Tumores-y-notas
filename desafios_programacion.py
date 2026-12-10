# -*- coding: utf-8 -*-
"""
Desafíos de programación — código de los dos desafíos (entrega única)

PARTE I  – Desafío 1: Clasificación de histología colorrectal (TUMOR / NO TUMOR) con redes convolucionales.
           Exportado del notebook Colorectal_histology_LeNet5_notebook.ipynb (ejecutado en ~/desafio1).
PARTE II – Desafío 2: Detección de incoherencias en evaluación por pares (regresión sobre texto).
           Exportado del notebook peer_assessment_d2.ipynb (ejecutado en ~/desafio2).

Las celdas de texto de los notebooks aparecen como comentarios y cada celda está separada por "# %%".
Cada parte se ejecutó en su propia carpeta. Para ejecutar el fichero completo hay que tener en la misma carpeta
los ficheros de resultados de las dos partes (resultados_cv.json, oof_*.npy, y_binaria.npy, resultados_cv_d2.json,
d2_oof_*.npy); sus nombres no coinciden. Los experimentos que ya tienen sus 10 pliegues guardados no se vuelven
a entrenar: solo se imprime su resumen.

Dependencias: Python 3.13, TensorFlow 2.20, tensorflow-datasets, scikit-learn, SciPy, pandas, matplotlib,
IPython, NLTK, LIME y wordcloud.
"""



# ====================================================================================================
# # PARTE I – DESAFÍO 1: Clasificación de histología colorrectal

# %%
# # Colorectal histology dataset with LeNet 5

# %%
# # Preview: Neural Network examples with `tf.keras`
#
# - `tf.keras` Software (http://keras.io/);
#
# - Visual example of LeNet-5 (http://yann.lecun.com/exdb/lenet/) using MNIST digits dataset;
#
# - Examples with common neural network topologies (https://machinelearningmastery.com/tensorflow-tutorial-deep-learning-with-tf-keras/).

# %%
# ## Colorectal histology
#
# Methods to diagnose colorectal using histology images (<https://zenodo.org/record/53169#.XGZemKwzbmG>, <https://www.tensorflow.org/datasets/catalog/colorectal_histology>)
#
# In this case, the purpose is to classify the type of histology in a given image in the following categories:
#
# - 0: TUMOR
# - 1: STROMA
# - 2: COMPLEX
# - 3: LYMPHO
# - 4: DEBRIS
# - 5: MUCOSA
# - 6: ADIPOSE
# - 7: EMPTY

# %%
# ## Cómo usar este notebook (leer antes de ejecutar)
#
# Notebook del **Desafío 1**:   clasificación binaria TUMOR / NO TUMOR con validación cruzada estratificada de 10 pliegues. 
#                               Se ejecuta en local (VS Code + WSL2 Ubuntu, Python 3.13, TensorFlow 2.20, GPU RTX 3050 Ti). 
#                               El baseline se ejecutó en Google Colab con las mismas particiones.
#
# **Después de abrir o reiniciar el kernel, ejecuta en este orden** (una celda cada vez, nunca *Run All*):
#
# 1. Imports → 2. GPU → 3. `silenciar_stderr` → 4. Constantes → 5. `load_data`, `plot_symbols` y `cnn_model` → 
# 6. `X, y = load_data(...)` → 7. **Binarizar `y`** → 
# 8. Validación cruzada (`from sklearn.model_selection import StratifiedKFold`) → 
# 9. Comprobación de particiones → 10. Modelos → 11. Optimizadores → 
# 12. Solo el experimento o análisis que toque (si usa aumento de datos, antes su celda `a3_con_aug` / `a3_con_aug_suave`).
#
# - Los resultados se guardan en `resultados_cv.json` **después de cada pliegue**. 
#   Si el kernel se cae, se reinicia, se repiten los pasos 1–11 y se relanza la misma celda: continúa desde el último pliegue guardado.
# - Si un experimento ya tiene sus 10 pliegues, volver a ejecutar su celda **no entrena nada**: solo imprime el resumen. 
#   Lo mismo con `predicciones_oof`: si el `.npy` ya está completo, solo lo carga.
# - El paso 7 es imprescindible: sin él, `y` tiene 8 clases y la pérdida da NaN (incidencia del 30/09/2026).
# - Si la GPU se queda sin memoria (`ResourceExhaustedError`), reiniciar el kernel y relanzar: la memoria se libera y el experimento continúa.
#
# **Modelo final: D1** = A3 (CNN profunda + BatchNorm + Dropout) + Adam (lr 1e-4), sin pesos de clase y sin aumento de datos.
# - **Nivel medio (al final del notebook):** análisis de errores y Grad-CAM (memoria, Parte I, apartado 8). Necesitan los pasos 1–11. La celda *Análisis de errores* no entrena nada: usa las predicciones out-of-fold (`oof_D1_A3_adam_sin_pesos.npy`) y `y_binaria.npy`. Grad-CAM reentrena el modelo final en los 7 pliegues que contienen las imágenes analizadas y los guarda como `modelo_D1_pliegue<i>.keras`; si ya existen, solo los carga.

# %%
# ## Importar paquetes

# %%
# Silenciar los mensajes internos de TensorFlow (avisos de XLA, ptxas, memoria de la GPU...).
# Tiene que ir ANTES de importar TensorFlow. Los errores de Python se siguen mostrando.
# Si algo falla sin explicación, cambiar '2' por '0' para ver todos los mensajes.
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Gestor de memoria de la GPU que fragmenta menos (no cambia los resultados)
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

# Librerías de datos, gráficos y métricas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sklearn
from sklearn.model_selection import train_test_split   # partición simple 75/25 del apartado 5.2 (comentada)
from sklearn.utils import class_weight                  # pesos de clase para el desbalance 12,5 / 87,5
from sklearn import metrics                             # AUC, accuracy, F1, matriz de confusión

# TensorFlow / Keras y el conjunto de datos
import tensorflow as tf
import tensorflow_datasets as tfds

from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers

tf.get_logger().setLevel('ERROR')   # silencia también los avisos de la parte Python de TensorFlow

print(tf.__version__)

# %%
# GPU: reservar memoria poco a poco en vez de toda de golpe.
# La RTX 3050 Ti solo tiene ~1,75 GB útiles; sin esto TensorFlow la llena al arrancar.
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
print(tf.config.list_physical_devices('GPU'))

# %%
# Silenciar los mensajes internos de TensorFlow durante el entrenamiento.
# Los mensajes de C++ (XLA, ptxas, memoria de la GPU) van a un canal aparte (stderr);
# esto lo redirige a la "papelera" mientras dura el bloque `with`.
# Los print de Python (pliegues y resumen) y los errores de Python se siguen viendo.
import contextlib
import sys

@contextlib.contextmanager
def silenciar_stderr():
    sys.stderr.flush()
    copia = os.dup(2)                       # guarda el stderr original
    with open(os.devnull, 'w') as nulo:
        os.dup2(nulo.fileno(), 2)           # stderr → /dev/null
        try:
            yield
        finally:
            os.dup2(copia, 2)               # restaura el stderr original
            os.close(copia)

# %%
# ## Constantes globales

# %%
batch_size = 32     # imágenes por lote al entrenar
nb_classes = 2      # 2 = binario TUMOR / NO TUMOR (8 = las 8 clases originales)
epochs = 25         # épocas de entrenamiento por pliegue

# Tamaño al que se redimensionan las imágenes (las originales ya son de 150×150)
img_rows, img_cols = 150, 150

# %%
# ## Carga de la base de datos

# %%
def load_data(name="colorectal_histology", img_size=(150, 150)):
    """Descarga (la primera vez) y carga las 5000 imágenes del dataset.

    Devuelve:
        X: array (5000, alto, ancho, 3) con píxeles en [0, 1]
        y: array (5000,) con las 8 etiquetas originales (0 = TUMOR ... 7 = EMPTY)
    """
    # Todo el preprocesamiento se hace en la CPU para no llenar la memoria de la GPU
    # (si se hace en la GPU da ResourceExhaustedError)
    with tf.device('/CPU:0'):
        # batch_size=-1 carga todo el dataset de una vez en un diccionario de tensores
        ds = tfds.load(name, split=tfds.Split.TRAIN, batch_size=-1)

        images = tf.cast(ds['image'], tf.float32) / 255.0   # normalizar a [0, 1]
        images = tf.image.resize(images, img_size)            # redimensionar

        return tfds.as_numpy(images), tfds.as_numpy(ds['label'])

# %%
# ## Visualizar imágenes

# %%
def plot_symbols(X, y, n=15):
    """Muestra n imágenes al azar con el título 'etiqueta-índice'."""
    index = np.random.randint(len(y), size=n)
    plt.figure(figsize=(25, 2))
    for i in np.arange(n):
        ax = plt.subplot(1, n, i + 1)
        plt.imshow(X[index[i], :, :, :])
        plt.gray()
        ax.set_title(f'{y[index[i]]}-{index[i]}')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    plt.show()

# %%
# ## Build LeNet5 structure
#
# <center><img src="https://www.dlsi.ua.es/~juanra/UA/curso_verano_DL/images/LeNet5.jpg"></center>

# %%
# BASELINE: LeNet-5 original del profesor (activación sigmoide).
# No lleva capa Input: Keras deduce el tamaño de entrada al entrenar.
# Tiene 2.232.846 parámetros, casi todos en la Dense(120) que va tras el Flatten.

def cnn_model():
    model = Sequential()

    model.add(layers.Conv2D(6, (5, 5), activation='sigmoid'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Conv2D(16, (5, 5), activation='sigmoid'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Flatten())

    model.add(layers.Dense(120, activation='sigmoid'))
    model.add(layers.Dense(84, activation='sigmoid'))
    model.add(layers.Dense(nb_classes, activation='softmax'))   # 2 salidas: P(TUMOR), P(NO TUMOR)

    return model

# %%
# ## Programa principal
#
# ### Cargar datos

# %%
with silenciar_stderr():            # oculta los mensajes internos de TensorFlow al cargar
    X, y = load_data(img_size=(img_rows, img_cols))

print(X.shape, 'imágenes')
print(img_rows, 'x', img_cols, 'tamaño de imagen')
print(epochs, 'épocas')

# %%
# ### Binarizar las etiquetas (imprescindible)
#
# La clase 0 (TUMOR) se queda en 0 y las clases 1–7 pasan a 1 (NO TUMOR). **Hay que volver a ejecutar esta celda cada vez que se ejecuta `load_data`.**

# %%
if nb_classes == 2:
    y[y > 0] = 1

# Comprobación: tiene que salir [0 1] con [625 4375]
print(np.unique(y, return_counts=True))

# %%
# ### Ejemplos del dataset

# %%
plot_symbols(X, y, 15)

# %%
# ### Número de ejemplos por clase

# %%
pd.DataFrame({'ncount':pd.Series(y).value_counts(), '% ncount':pd.Series(y).value_counts(normalize=True)*100})

# %%
# ## Partición simple 75/25 (apartado 5.2 de la memoria, ejecutada en Colab)
#
# Ejemplo de partida del profesor con una sola partición 75/25. Se ejecutó en Colab y sus resultados aparecen en el 
# apartado 5.2 de la memoria. Se deja comentado porque `train_test_split` duplica las imágenes en memoria (~1,3 GB de RAM); 
# el resto de resultados se obtiene con validación cruzada (sección siguiente).

# %%
# Comentado: partición simple 75/25 (resultados del apartado 5.2, ejecutada en Colab)
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
#
# print(f'X_train {X_train.shape} X_test {X_test.shape}')
# print(f'y_train {y_train.shape} y_test {y_test.shape}')

# %%
# Comentado: partición simple 75/25 (resultados del apartado 5.2, ejecutada en Colab)
# # Compute the inverse class frequency
# weights = class_weight.compute_class_weight(
#     class_weight='balanced',
#     classes=np.unique(y_train),
#     y=y_train
# )
# class_weights = dict(enumerate(weights))
# print(class_weights)
#
# model = cnn_model()
#
# model.compile(loss='sparse_categorical_crossentropy',optimizer='sgd', metrics=['accuracy'])
#
# # Entrenar pasando class_weight
# model.fit(
#     X_train, y_train,
#     batch_size=batch_size,
#     epochs=epochs,
#     validation_split=0.1,
#     class_weight=class_weights,
#     verbose=2
# )
#
# print(model.summary())

# %%
# Comentado: partición simple 75/25 (resultados del apartado 5.2, ejecutada en Colab)
# loss, acc = model.evaluate(X_test, y_test, batch_size=batch_size)
# print(f'loss: {loss:.2f} acc: {acc:.2f}')

# %%
# Comentado: partición simple 75/25 (resultados del apartado 5.2, ejecutada en Colab)
# # Output prediction for the first five X_test images
# model.predict(X_test[:5], batch_size=batch_size)

# %%
# Comentado: partición simple 75/25 (resultados del apartado 5.2, ejecutada en Colab)
# y_scores = model.predict(X_test) # Confidence prediction per class
# y_pred = y_scores.argmax(axis=1) # Select classes with most confidence prediction
#
# if nb_classes ==  2:
#   print(f'AUC {metrics.roc_auc_score(y_test, np.round(y_scores[:,1],2)):.4f} ')
# else:
#   print(f'AUC {metrics.roc_auc_score(y_test, y_scores, multi_class = "ovr"):.4f} ')

# %%
# Comentado: partición simple 75/25 (resultados del apartado 5.2, ejecutada en Colab)
# print('Predictions', pd.Series(y_pred).value_counts(),'\n')
#
# print('Confusion matrix')
# print(metrics.confusion_matrix(y_test,y_pred),'\n')
#
# target_names = ['TUMOR', 'HEALTHY'] if nb_classes ==  2 else ['TUMOR','STROMA','COMPLEX','LYMPHO','DEBRIS','MUCOSA','ADIPOSE','EMPTY']
#
# print(metrics.classification_report(y_test, y_pred, target_names=target_names))

# %%
# ## Validación cruzada estratificada de 10 pliegues
#
# Esta celda:   (1) crea las 10 particiones, siempre las mismas gracias a `random_state=42`; 
#               (2) carga los resultados ya guardados en `resultados_cv.json` e imprime cuántos pliegues tiene cada experimento; 
#               (3) define `evaluar_cv`, que entrena y evalúa un modelo en los 10 pliegues.
#
# **Ejecutarla siempre después de binarizar `y`**: si se ejecuta con las 8 clases, las particiones cambian y dejan de ser comparables entre experimentos.

# %%
from sklearn.model_selection import StratifiedKFold
import json
import os
import gc

SEED = 42
N_SPLITS = 10
RUTA_RESULTADOS = 'resultados_cv.json'

# Particiones fijas: se generan UNA vez y se reutilizan en todos los experimentos.
# Cada pliegue conserva la proporción 12,5 % TUMOR / 87,5 % NO TUMOR.
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
folds = list(skf.split(X, y))

# Recupera los resultados guardados de ejecuciones anteriores (si existen)
resultados = {}
if os.path.exists(RUTA_RESULTADOS):
    with open(RUTA_RESULTADOS) as f:
        resultados = json.load(f)
for k, v in resultados.items():
    print(f'{k}: {len(v["auc"])}/{N_SPLITS} pliegues')


def guardar_resultados():
    """Escribe el diccionario `resultados` completo en el JSON."""
    with open(RUTA_RESULTADOS, 'w') as f:
        json.dump(resultados, f, indent=2)


def evaluar_cv(nombre, build_fn, optimizer_fn, epochs=25, batch_size=32,
               usar_class_weight=True):
    """Entrena y evalúa un modelo con validación cruzada de 10 pliegues.

    nombre:       clave con la que se guarda en el JSON (p. ej. 'B1_A3_adam')
    build_fn:     función que devuelve un modelo NUEVO sin entrenar
    optimizer_fn: función que devuelve un optimizador NUEVO (uno por pliegue)

    Es reanudable: si el experimento ya tiene pliegues guardados, sigue desde el
    siguiente; si ya tiene los 10, solo imprime el resumen.
    Devuelve la lista de los AUC de los 10 pliegues.
    """
    r = resultados.setdefault(nombre, {'auc': [], 'acc': [], 'f1_tumor': []})
    hechos = len(r['auc'])
    if 0 < hechos < N_SPLITS:
        print(f'Continuando {nombre} desde el pliegue {hechos + 1}')

    for i, (train_idx, test_idx) in enumerate(folds, 1):
        if i <= hechos:
            continue                                   # pliegue ya calculado
        keras.backend.clear_session()                  # libera el modelo del pliegue anterior
        keras.utils.set_random_seed(SEED + i)          # misma semilla por pliegue → reproducible
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Pesos de clase 'balanced' calculados SOLO con el entrenamiento del pliegue
        # (TUMOR pesa ~4, NO TUMOR ~0,57) para compensar el desbalance
        cw = None
        if usar_class_weight:
            w = class_weight.compute_class_weight('balanced',
                                                  classes=np.unique(y_tr), y=y_tr)
            cw = dict(enumerate(w))

        model = build_fn()
        model.compile(loss='sparse_categorical_crossentropy',
                      optimizer=optimizer_fn(), metrics=['accuracy'])
        model.fit(X_tr, y_tr, batch_size=batch_size, epochs=epochs,
                  class_weight=cw, verbose=0)

        scores = model.predict(X_te, batch_size=batch_size, verbose=0)  # probabilidades (n, 2)
        y_pred = scores.argmax(axis=1)                                     # umbral 0,5

        # AUC con la probabilidad de NO TUMOR (columna 1), sin redondear
        r['auc'].append(float(metrics.roc_auc_score(y_te, scores[:, 1])))
        r['acc'].append(float(metrics.accuracy_score(y_te, y_pred)))
        # F1 de la clase TUMOR (pos_label=0): la que importa clínicamente
        r['f1_tumor'].append(float(metrics.f1_score(y_te, y_pred, pos_label=0)))
        guardar_resultados()  # guarda después de CADA pliegue
        print(f'Pliegue {i:2d}: AUC={r["auc"][-1]:.4f}  acc={r["acc"][-1]:.4f}  '
              f'F1_tumor={r["f1_tumor"][-1]:.4f}')
        del X_tr, X_te, model, scores
        gc.collect()                                   # libera RAM entre pliegues

    print(f'\n{nombre}: AUC = {np.mean(r["auc"]):.4f} ± {np.std(r["auc"]):.4f} | '
          f'acc = {np.mean(r["acc"]):.4f} ± {np.std(r["acc"]):.4f} | '
          f'F1_tumor = {np.mean(r["f1_tumor"]):.4f} ± {np.std(r["f1_tumor"]):.4f}')
    return r['auc']

# %%
# Comprobación de seguridad: las particiones deben ser las de siempre (y binaria, semilla 42).
# Tiene que salir [625 4375] y "Particiones correctas: True"
chk = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X, y))
print(np.unique(y, return_counts=True))
print('Particiones correctas:', all((a[1] == b[1]).all() for a, b in zip(chk, folds)))

# %%
# ### Qué hay en `resultados_cv.json`
#
# Cada clave es un experimento y guarda tres listas de 10 valores (uno por pliegue, en el orden de `folds`):
# `auc` (ROC-AUC con la probabilidad de NO TUMOR), `acc` (accuracy con umbral 0,5) y `f1_tumor` (F1 de la clase TUMOR).
#
# | Clave                               | Experimento               | Modelo                                                                    | Optimizador                           | Pesos de clase    | Dónde |
# |-------------------------------------|---------------------------|---------------------------------------------------------------------------|---------------------------------------|-------------------|-------|
# | `baseline_lenet_sigmoid_sgd`        | Baseline                  | LeNet-5 original, sigmoide (`cnn_model`)                                  | SGD                                   | Sí                | Colab |
# | `A1_lenet_relu_sgd`                 | A1                        | LeNet-5 con ReLU (`lenet_relu`)                                           | SGD                                   | Sí                | Local |
# | `A2_cnn_profunda_sgd`               | A2                        | CNN profunda con GlobalAveragePooling (`cnn_profunda`)                    | SGD                                   | Sí                | Local |
# | `A3_cnn_profunda_bn_dropout_sgd`    | A3                        | A2 + BatchNormalization + Dropout (`cnn_profunda_bn_dropout`)             | SGD                                   | Sí                | Local |
# | `B1_A3_adam`                        | B1                        | A3                                                                        | Adam, lr 1e-4                         | Sí                | Local |
# | `B2_A3_adamw`                       | B2                        | A3                                                                        | AdamW, lr 1e-4, weight decay 1e-4     | Sí                | Local |
# | `B3_A3_rmsprop`                     | B3                        | A3                                                                        | RMSprop, lr 1e-4                      | Sí                | Local |
# | `C1_A3_adam_aug`                    | C1                        | A3 + aumento fuerte: volteos, rotación ±90° y contraste (`a3_con_aug`)    | Adam, lr 1e-4                         | Sí                | Local |
# | `C2_A3_adam_aug_suave`              | C2                        | A3 + aumento suave: volteos + giros de 90° exactos (`a3_con_aug_suave`)   | Adam, lr 1e-4                         | Sí                | Local |
# | `D1_A3_adam_sin_pesos`              | **D1 (modelo final)**     | A3                                                                        | Adam, lr 1e-4                         | **No**            | Local |
#
# Notas: los pliegues 1–8 de A3 se guardaron a mano con 4 decimales tras un bloqueo del kernel (el resto tiene precisión completa). 
# B3 se cortó tras el pliegue 8 por un apagado y C1 dos veces por falta de memoria de la GPU; ambos se reanudaron sin cambiar nada.
#
# Otros archivos generados: `oof_D1_A3_adam_sin_pesos.npy` y `oof_B1_A3_adam.npy` (probabilidad de TUMOR de las 5000 imágenes, out-of-fold),
#  `y_binaria.npy` (etiquetas binarias) y `curva_roc_final.png`.

# %%
# ## Experimentos
#
# ### Baseline (ejecutado en Colab)

# %%
# Ya está completo en el JSON: ejecutarla solo imprime el resumen (no vuelve a entrenar).
aucs_baseline = evaluar_cv('baseline_lenet_sigmoid_sgd',
                           build_fn=cnn_model,
                           optimizer_fn=lambda: 'sgd')

# %%
# ### Paso 3: arquitecturas (todas con SGD, 25 épocas, batch 32 y pesos de clase)

# %%
input_shape = X.shape[1:]  # (150, 150, 3)

def lenet_relu():
    """A1: LeNet-5 idéntica al baseline pero con ReLU en lugar de sigmoide.
    2.232.846 parámetros."""
    return Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(6, (5, 5), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(16, (5, 5), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(120, activation='relu'),
        layers.Dense(84, activation='relu'),
        layers.Dense(nb_classes, activation='softmax'),
    ])

def cnn_profunda():
    """A2: 3 bloques Conv 3×3 (32, 64, 128 filtros) + ReLU + MaxPooling.
    GlobalAveragePooling en vez de Flatten: 110.018 parámetros (~20 veces menos que A1)."""
    return Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dense(nb_classes, activation='softmax'),
    ])

def cnn_profunda_bn_dropout():
    """A3: A2 + BatchNormalization en cada bloque + Dropout 0,5 en la parte densa.
    110.690 parámetros (incluye los no entrenables de BatchNorm)."""
    def bloque(filtros):
        # Conv sin sesgo (BatchNorm ya lo aporta) → BatchNorm → ReLU → MaxPooling
        return [layers.Conv2D(filtros, (3, 3), padding='same', use_bias=False),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.MaxPooling2D()]
    return Sequential([
        layers.Input(shape=input_shape),
        *bloque(32), *bloque(64), *bloque(128),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(nb_classes, activation='softmax'),
    ])

# Para la memoria: número de parámetros de cada modelo
for f in (lenet_relu, cnn_profunda, cnn_profunda_bn_dropout):
    print(f.__name__, f().count_params())

# %%
# A1: LeNet-5 con ReLU + SGD
with silenciar_stderr():
    aucs_a1 = evaluar_cv('A1_lenet_relu_sgd', lenet_relu, lambda: 'sgd')

# %%
# A2: CNN profunda + SGD
with silenciar_stderr():
    aucs_a2 = evaluar_cv('A2_cnn_profunda_sgd', cnn_profunda, lambda: 'sgd')

# %%
# A3: CNN profunda + BatchNorm + Dropout + SGD
with silenciar_stderr():
    aucs_a3 = evaluar_cv('A3_cnn_profunda_bn_dropout_sgd', cnn_profunda_bn_dropout, lambda: 'sgd')

# %%
# ### Paso 4: optimizadores (arquitectura A3; todos con lr 1e-4)

# %%
# Optimizadores adaptativos. Se usa learning_rate=1e-4 en los tres para compararlos en igualdad.
# (Los NaN del primer intento NO se debían al learning rate sino a no haber binarizado y.)
from tensorflow.keras.optimizers import Adam, AdamW, RMSprop

# %%
# B1: A3 + Adam  ← mejor AUC, optimizador elegido
with silenciar_stderr():
    aucs_b1 = evaluar_cv('B1_A3_adam', cnn_profunda_bn_dropout, lambda: Adam(learning_rate=1e-4))

# %%
# B2: A3 + AdamW
with silenciar_stderr():
    aucs_b2 = evaluar_cv('B2_A3_adamw', cnn_profunda_bn_dropout, lambda: AdamW(learning_rate=1e-4, weight_decay=1e-4))

# %%
# B3: A3 + RMSprop
with silenciar_stderr():
    aucs_b3 = evaluar_cv('B3_A3_rmsprop', cnn_profunda_bn_dropout, lambda: RMSprop(learning_rate=1e-4))

# %%
# ### Paso 5: data augmentation (sobre A3 + Adam)
#
# **C1** (aumento fuerte) empeora respecto a B1; **C2** (aumento suave y exacto) empata con B1. Ver memoria, apartado 6.3.

# %%
# Las capas de aumento solo actúan al entrenar; al predecir dejan la imagen igual.
# En histología, una imagen girada o volteada sigue siendo el mismo tejido.
def a3_con_aug():
    aumento = tf.keras.Sequential([
        layers.RandomFlip('horizontal_and_vertical'),
        layers.RandomRotation(0.25, fill_mode='reflect'),   # giros de hasta ±90°
        layers.RandomContrast(0.1),                         # pequeñas diferencias de tinción
    ], name='aumento')
    return tf.keras.Sequential([
        layers.Input(shape=X.shape[1:]),
        aumento,
        cnn_profunda_bn_dropout(),
    ])

print(a3_con_aug().count_params())   # tiene que salir 110690, igual que A3

# %%
# C1: A3 + Adam + data augmentation
with silenciar_stderr():
    aucs_c1 = evaluar_cv('C1_A3_adam_aug', a3_con_aug, lambda: Adam(learning_rate=1e-4))

# %%
# Paso 5.2: data augmentation SUAVE y exacto
# Solo volteos + trasposición → las 8 orientaciones de un cuadrado (giros de 90° y espejos).
# No interpola ni rellena píxeles: cada imagen aumentada es el mismo tejido exacto.

class RandomTranspose(layers.Layer):
    """Traspone cada imagen (intercambia filas y columnas) con probabilidad 0,5.
    Solo actúa al entrenar; al predecir devuelve la imagen igual."""
    def call(self, x, training=None):
        if not training:
            return x
        mascara = tf.random.uniform((tf.shape(x)[0], 1, 1, 1)) < 0.5
        return tf.where(mascara, tf.transpose(x, [0, 2, 1, 3]), x)

def a3_con_aug_suave():
    aumento = tf.keras.Sequential([
        layers.RandomFlip('horizontal_and_vertical'),   # espejos horizontal y vertical
        RandomTranspose(),                               # + trasposición = giros de 90°
    ], name='aumento_suave')
    return tf.keras.Sequential([
        layers.Input(shape=X.shape[1:]),
        aumento,
        cnn_profunda_bn_dropout(),
    ])

# Comprobaciones: mismos parámetros que A3 y la capa no toca las imágenes al predecir
print(a3_con_aug_suave().count_params())                                       # 110690
print(np.array_equal(RandomTranspose()(X[:2], training=False).numpy(), X[:2]))  # True

# %%
# C2: A3 + Adam + data augmentation suave (volteos + giros de 90°)
with silenciar_stderr():
    aucs_c2 = evaluar_cv('C2_A3_adam_aug_suave', a3_con_aug_suave, lambda: Adam(learning_rate=1e-4))

# %%
# ### Paso 6.4: tratamiento del desbalance — D1 = B1 sin pesos de clase (modelo final)
#
# Mismo AUC que B1, pero mejor F1 de TUMOR y accuracy con el umbral de 0,5. Ver memoria, apartado 6.4.

# %%
# D1: igual que B1 (A3 + Adam, lr 1e-4) pero SIN pesos de clase.
# Sirve para medir el efecto de compensar el desbalance (12,5 % TUMOR / 87,5 % NO TUMOR).
with silenciar_stderr():
    aucs_d1 = evaluar_cv('D1_A3_adam_sin_pesos', cnn_profunda_bn_dropout,
                         lambda: Adam(learning_rate=1e-4), usar_class_weight=False)

# %%
# ## Resumen y tests de Wilcoxon
#
# Tabla con la media y la desviación estándar de cada experimento completo, y tests de Wilcoxon por pares sobre 
# los 10 pliegues (`zero_method='wilcox'`, `correction=False`, como en el material del profesor). 
# Unilateral (`greater`) = "¿A es mejor que B?"; bilateral (`two-sided`) = "¿son distintos?". Significativo si p < 0,05.

# %%
from scipy.stats import wilcoxon

# Tabla resumen (solo experimentos con los 10 pliegues)
tabla = pd.DataFrame({
    k: {'AUC media': np.mean(v['auc']), 'AUC DE': np.std(v['auc']),
        'Acc media': np.mean(v['acc']), 'F1 TUMOR media': np.mean(v['f1_tumor']),
        'F1 TUMOR DE': np.std(v['f1_tumor'])}
    for k, v in resultados.items() if len(v['auc']) == N_SPLITS
}).T.round(4)
display(tabla)

def comparar(a, b, metrica='auc', alternativa='greater'):
    """Test de Wilcoxon pareado entre los experimentos a y b."""
    res = wilcoxon(resultados[a][metrica], resultados[b][metrica],
                   alternative=alternativa, zero_method='wilcox', correction=False)
    sig = 'SÍ significativo' if res.pvalue < 0.05 else 'no significativo'
    print(f'{a} vs {b} [{metrica}, {alternativa}]: W = {res.statistic:.0f}, p = {res.pvalue:.5f} → {sig}')

# Arquitecturas
comparar('A1_lenet_relu_sgd', 'baseline_lenet_sigmoid_sgd')
comparar('A2_cnn_profunda_sgd', 'baseline_lenet_sigmoid_sgd')
comparar('A2_cnn_profunda_sgd', 'A1_lenet_relu_sgd')
comparar('A3_cnn_profunda_bn_dropout_sgd', 'baseline_lenet_sigmoid_sgd')
comparar('A3_cnn_profunda_bn_dropout_sgd', 'A2_cnn_profunda_sgd')
comparar('A3_cnn_profunda_bn_dropout_sgd', 'A2_cnn_profunda_sgd', 'f1_tumor', 'two-sided')
# Optimizadores
comparar('B1_A3_adam', 'A3_cnn_profunda_bn_dropout_sgd')
comparar('B1_A3_adam', 'A3_cnn_profunda_bn_dropout_sgd', 'f1_tumor', 'two-sided')
comparar('B2_A3_adamw', 'A3_cnn_profunda_bn_dropout_sgd')
comparar('B2_A3_adamw', 'B1_A3_adam', 'auc', 'two-sided')
comparar('B3_A3_rmsprop', 'A3_cnn_profunda_bn_dropout_sgd')
comparar('B1_A3_adam', 'B3_A3_rmsprop')
comparar('B3_A3_rmsprop', 'B1_A3_adam', 'f1_tumor', 'two-sided')
# Data augmentation
comparar('B1_A3_adam', 'C1_A3_adam_aug')
comparar('C1_A3_adam_aug', 'B1_A3_adam', 'f1_tumor', 'two-sided')
comparar('C2_A3_adam_aug_suave', 'B1_A3_adam', 'auc', 'two-sided')
comparar('C2_A3_adam_aug_suave', 'C1_A3_adam_aug')
comparar('C2_A3_adam_aug_suave', 'C1_A3_adam_aug', 'f1_tumor')
# Desbalance (D1 = sin pesos de clase)
comparar('D1_A3_adam_sin_pesos', 'B1_A3_adam', 'auc', 'two-sided')
comparar('D1_A3_adam_sin_pesos', 'B1_A3_adam', 'f1_tumor')
comparar('D1_A3_adam_sin_pesos', 'B1_A3_adam', 'acc')

# %%
# ## Análisis del modelo final (predicciones out-of-fold)
#
# Se reentrenan D1 y B1 guardando la probabilidad de TUMOR de cada imagen cuando estaba en el pliegue de test. 
# Con esas 5000 predicciones se calculan la matriz de confusión, la sensibilidad, la especificidad y la curva ROC. Ver memoria, apartado 6.5.

# %%
# Predicciones out-of-fold: cada imagen se predice con el modelo del pliegue en el que fue de TEST.
# Se entrena igual que en evaluar_cv (mismas particiones, misma semilla por pliegue), pero aquí
# se guarda la probabilidad de TUMOR de cada imagen en 'oof_<nombre>.npy' tras cada pliegue.
# Es reanudable: si se corta, al relanzarla salta los pliegues ya hechos.

def predicciones_oof(nombre, build_fn, optimizer_fn, epochs=25, batch_size=32,
                     usar_class_weight=True):
    ruta = f'oof_{nombre}.npy'
    p_tumor = np.load(ruta) if os.path.exists(ruta) else np.full(len(y), np.nan)

    for i, (train_idx, test_idx) in enumerate(folds, 1):
        if not np.isnan(p_tumor[test_idx]).any():
            continue                                   # pliegue ya hecho
        keras.backend.clear_session()
        keras.utils.set_random_seed(SEED + i)          # misma semilla que en evaluar_cv
        X_tr, y_tr = X[train_idx], y[train_idx]
        cw = None
        if usar_class_weight:
            w = class_weight.compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
            cw = dict(enumerate(w))
        model = build_fn()
        model.compile(loss='sparse_categorical_crossentropy',
                      optimizer=optimizer_fn(), metrics=['accuracy'])
        model.fit(X_tr, y_tr, batch_size=batch_size, epochs=epochs,
                  class_weight=cw, verbose=0)
        scores = model.predict(X[test_idx], batch_size=batch_size, verbose=0)

        p_tumor[test_idx] = scores[:, 0]               # probabilidad de TUMOR
        np.save(ruta, p_tumor)                         # guarda tras cada pliegue

        auc = metrics.roc_auc_score(y[test_idx], scores[:, 1])
        ref = resultados[nombre]['auc'][i - 1] if nombre in resultados else float('nan')
        print(f'Pliegue {i:2d}: AUC={auc:.4f}   (en el JSON: {ref:.4f})')
        del X_tr, model, scores
        gc.collect()

    print(f'{nombre}: predicciones guardadas en {ruta}')
    return p_tumor

# %%
# Modelo final D1 (sin pesos de clase)
with silenciar_stderr():
    p_d1 = predicciones_oof('D1_A3_adam_sin_pesos', cnn_profunda_bn_dropout,
                            lambda: Adam(learning_rate=1e-4), usar_class_weight=False)

# %%
# B1 (con pesos de clase), para comparar
with silenciar_stderr():
    p_b1 = predicciones_oof('B1_A3_adam', cnn_profunda_bn_dropout,
                            lambda: Adam(learning_rate=1e-4), usar_class_weight=True)

# %%
# Matriz de confusión, sensibilidad, especificidad, precisión y curva ROC (umbral 0,5)
es_tumor = (y == 0)

def resumen_umbral(nombre, p_tumor, umbral=0.5):
    pred_tumor = p_tumor >= umbral
    cm = metrics.confusion_matrix(es_tumor, pred_tumor, labels=[True, False])
    vp, fn = cm[0]          # tumores detectados / tumores que se escapan
    fp, vn = cm[1]          # falsas alarmas / sanos bien clasificados
    sens = vp / (vp + fn); esp = vn / (vn + fp); prec = vp / (vp + fp)
    f1 = 2 * prec * sens / (prec + sens)
    print(f'--- {nombre} ---')
    print(f'Tumores detectados (VP): {vp}   tumores que se escapan (FN): {fn}')
    print(f'Falsas alarmas (FP):     {fp}   sanos bien clasificados (VN): {vn}')
    print(f'Sensibilidad = {sens:.4f} | Especificidad = {esp:.4f} | '
          f'Precisión = {prec:.4f} | F1 TUMOR = {f1:.4f}\n')
    return 1 - esp, sens

plt.figure(figsize=(6, 6))
for nombre, p in [('D1 sin pesos (final)', p_d1), ('B1 con pesos', p_b1)]:
    fpr, tpr, _ = metrics.roc_curve(es_tumor, p)
    auc = metrics.roc_auc_score(es_tumor, p)
    linea, = plt.plot(fpr, tpr, label=f'{nombre} (AUC = {auc:.4f})')
    x0, y0 = resumen_umbral(nombre, p)
    plt.scatter([x0], [y0], color=linea.get_color(), zorder=3)   # punto de trabajo con umbral 0,5
plt.plot([0, 1], [0, 1], 'k--', lw=0.8)
plt.xlabel('1 - Especificidad (falsas alarmas)')
plt.ylabel('Sensibilidad (tumores detectados)')
plt.title('Curva ROC (predicciones out-of-fold, 5000 imágenes)')
plt.legend(loc='lower right')
plt.savefig('curva_roc_final.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# Ilustrativo: si a D1 se le baja el umbral a 0,2 se acerca al punto de trabajo de B1
# (más tumores detectados a cambio de más falsas alarmas).
# OJO: este umbral se ha elegido mirando las predicciones de test; en una aplicación real
# habría que fijarlo con los datos de entrenamiento de cada pliegue.
resumen_umbral('D1 con umbral 0,2 (ilustrativo)', p_d1, umbral=0.2);

# %%
# Guardar las etiquetas binarias (0 = TUMOR, 1 = NO TUMOR) para dibujar la curva ROC fuera del notebook (memoria)
np.save('y_binaria.npy', y)
print(np.unique(y, return_counts=True))   # debe salir [625 4375]

# %%
# ## Conclusión de los experimentos
#
# | Paso                | Mejor opción                              | Por qué                                                           |
# |---------------------|-------------------------------------------|-------------------------------------------------------------------|
# | Arquitectura        | A3: CNN profunda + BatchNorm + Dropout    | Mejor AUC, significativo frente a A2, A1 y baseline               |
# | Optimizador         | Adam (lr 1e-4)                            | Mejor AUC; AdamW empata; RMSprop y SGD peores                     |
# | Data augmentation   | Sin aumento                               | El fuerte empeora; el suave empata, así que no compensa su coste  |
# | Desbalance          | Sin pesos de clase                        | Mismo AUC, mejor F1 y accuracy con umbral 0,5                     |
#
# **Modelo final (D1):** AUC 0,9933 ± 0,0037, accuracy 0,974, F1 de TUMOR 0,897. Con umbral 0,5 detecta 569 de 625 tumores (sensibilidad 0,910) 
# con 72 falsas alarmas de 4375 tejidos sanos. Para un uso de cribado convendría bajar el umbral.

# %%
# ## Figuras adicionales para la memoria
#
# Mosaico de la portada (Figura 2), falsas alarmas según el tejido real (apartado 6.5) y ejemplos de aumento de datos (apartado 3). No entrenan nada.

# %%
# Imagen para la portada: mosaico con ejemplos reales del dataset (3 de cada una de las 8 clases).
# Fuente: Kather et al. (2016), Zenodo 53169, licencia CC BY 4.0 → hay que citarlo bajo la imagen.
nombres = ['TUMOR', 'STROMA', 'COMPLEX', 'LYMPHO', 'DEBRIS', 'MUCOSA', 'ADIPOSE', 'EMPTY']
n_por_clase = 3

with silenciar_stderr():
    ds = tfds.load('colorectal_histology', split='train', as_supervised=True)

ejemplos = {c: [] for c in range(8)}
for img, lab in tfds.as_numpy(ds):
    if len(ejemplos[int(lab)]) < n_por_clase:
        ejemplos[int(lab)].append(img)
    if all(len(v) == n_por_clase for v in ejemplos.values()):
        break

fig, axes = plt.subplots(n_por_clase, 8, figsize=(16, 6.6))
for c in range(8):
    for f in range(n_por_clase):
        ax = axes[f, c]
        ax.imshow(ejemplos[c][f])
        ax.set_xticks([]); ax.set_yticks([])
        for borde in ax.spines.values():          # TUMOR con borde rojo, el resto sin borde
            borde.set_visible(c == 0)
            borde.set_edgecolor('#c0392b'); borde.set_linewidth(3)
    axes[0, c].set_title(nombres[c], fontsize=13, fontweight='bold',
                         color='#c0392b' if c == 0 else 'black')
plt.subplots_adjust(wspace=0.04, hspace=0.04)
plt.savefig('portada_mosaico.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.show()

# %%
# Comprobar la hipótesis del apartado 2: ¿de qué tejidos vienen los errores del modelo?
# Usa las predicciones out-of-fold guardadas (no entrena nada) y las etiquetas originales de 8 clases.
nombres = ['TUMOR', 'STROMA', 'COMPLEX', 'LYMPHO', 'DEBRIS', 'MUCOSA', 'ADIPOSE', 'EMPTY']

with silenciar_stderr(), tf.device('/CPU:0'):
    y8 = tfds.as_numpy(tfds.load('colorectal_histology', split='train', batch_size=-1)['label'])
y_bin = np.load('y_binaria.npy')

# Comprobación: las etiquetas de 8 clases están en el mismo orden que las usadas en los experimentos
print('Mismo orden que en los experimentos:', np.array_equal((y8 != 0).astype(int), y_bin))

for nombre, ruta in [('D1 sin pesos (final)', 'oof_D1_A3_adam_sin_pesos.npy'),
                     ('B1 con pesos', 'oof_B1_A3_adam.npy')]:
    pred_tumor = np.load(ruta) >= 0.5
    tabla = pd.DataFrame({
        'imágenes': [int((y8 == c).sum()) for c in range(8)],
        'predichas TUMOR': [int(pred_tumor[y8 == c].sum()) for c in range(8)],
    }, index=nombres)
    tabla['% predichas TUMOR'] = (100 * tabla['predichas TUMOR'] / tabla['imágenes']).round(1)
    print(f'\n--- {nombre} (umbral 0,5) ---')
    print('Fila TUMOR = tumores detectados. Resto de filas = falsas alarmas que vienen de cada tejido.')
    display(tabla)

# %%
# Figura para el apartado 3: ejemplos de aumento de datos sobre una imagen real de TUMOR
with silenciar_stderr(), tf.device('/CPU:0'):
    ds = tfds.load('colorectal_histology', split='train', as_supervised=True)
img = next(im for im, lab in tfds.as_numpy(ds) if lab == 0).astype('float32') / 255.0

tf.keras.utils.set_random_seed(7)
fuerte = tf.keras.Sequential([layers.RandomFlip('horizontal_and_vertical'),
                              layers.RandomRotation(0.25, fill_mode='reflect'),
                              layers.RandomContrast(0.1)])
suaves = [np.rot90(img, 1), np.fliplr(img), np.transpose(img, (1, 0, 2))]
fuertes = [np.clip(fuerte(img[None], training=True)[0].numpy(), 0, 1) for _ in range(3)]

paneles = [('Original', img)] + [('C2 · suave', s) for s in suaves] + [('C1 · fuerte', s) for s in fuertes]
fig, axes = plt.subplots(1, 7, figsize=(17, 3))
for ax, (t, im) in zip(axes, paneles):
    ax.imshow(im); ax.axis('off')
    ax.set_title(t, fontsize=11, color='#2a6fdb' if 'C2' in t else ('#c0392b' if 'C1' in t else 'black'))
plt.savefig('fig_ejemplos_aumento.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.show()

# %%
# ## Nivel medio — Análisis de errores y explicabilidad (Grad-CAM)
#
# Ver memoria, Parte I, apartado 8. Las dos primeras celdas no entrenan nada: usan las predicciones out-of-fold del 
# modelo final para mostrar las 3 falsas alarmas y los 3 tumores perdidos con más seguridad, junto a 3 tumores bien detectados como referencia (Figura 15).

# %%
# Análisis de errores — cargar imágenes y predicciones out-of-fold del modelo final (no entrena nada)
nombres = ['TUMOR', 'STROMA', 'COMPLEX', 'LYMPHO', 'DEBRIS', 'MUCOSA', 'ADIPOSE', 'EMPTY']

with silenciar_stderr(), tf.device('/CPU:0'):
    todo = tfds.load('colorectal_histology', split='train', batch_size=-1)
imgs = tfds.as_numpy(todo['image'])          # imágenes originales (sin normalizar), mismo orden que en los experimentos
y8 = tfds.as_numpy(todo['label'])            # 8 clases originales
y_bin = np.load('y_binaria.npy')
p_tumor = np.load('oof_D1_A3_adam_sin_pesos.npy')   # probabilidad de TUMOR de cada imagen (out-of-fold)
print('Mismo orden que en los experimentos:', np.array_equal((y8 != 0).astype(int), y_bin))

es_tumor = (y8 == 0)
# Tumores que se escapan (FN), ordenados de menor a mayor probabilidad de TUMOR: los más "seguros" y equivocados
fn = np.where(es_tumor & (p_tumor < 0.5))[0]
fn = fn[np.argsort(p_tumor[fn])]
# Falsas alarmas (FP), ordenadas de mayor a menor probabilidad de TUMOR
fp = np.where(~es_tumor & (p_tumor >= 0.5))[0]
fp = fp[np.argsort(-p_tumor[fp])]
# Tumores bien detectados con más seguridad (para comparar)
ok = np.where(es_tumor & (p_tumor >= 0.5))[0]
ok = ok[np.argsort(-p_tumor[ok])]

print(f'Tumores que se escapan: {len(fn)} | con P(tumor) < 0,1: {(p_tumor[fn] < 0.1).sum()}')
print(f'Falsas alarmas: {len(fp)} | con P(tumor) > 0,9: {(p_tumor[fp] > 0.9).sum()}\n')
print('Los 5 tumores que se escapan con más seguridad:')
for i in fn[:5]:
    print(f'  imagen {i}: P(tumor) = {p_tumor[i]:.3f}')
print('Las 5 falsas alarmas con más seguridad:')
for i in fp[:5]:
    print(f'  imagen {i}: tejido real {nombres[y8[i]]}, P(tumor) = {p_tumor[i]:.3f}')

# %%
# Figura para la memoria: 3 falsas alarmas, 3 tumores que se escapan y 3 tumores bien detectados (para comparar)
filas = [('Falsas alarmas (sano → TUMOR)', fp[:3]),
         ('Tumores que se escapan (TUMOR → sano)', fn[:3]),
         ('Tumores bien detectados (referencia)', ok[:3])]

fig, axes = plt.subplots(3, 3, figsize=(9, 10))
for f, (titulo_fila, indices) in enumerate(filas):
    for c, i in enumerate(indices):
        ax = axes[f, c]
        ax.imshow(imgs[i])
        ax.set_xticks([]); ax.set_yticks([])
        pred = 'TUMOR' if p_tumor[i] >= 0.5 else 'NO TUMOR'
        color = '#c0392b' if (pred == 'TUMOR') != es_tumor[i] else '#1e7d32'
        ax.set_title(f'Real: {nombres[y8[i]]}\nPredicho: {pred} · P(tumor) = {p_tumor[i]:.2f}',
                     fontsize=9, color=color)
    axes[f, 0].set_ylabel(titulo_fila, fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_errores_d1.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# ### Grad-CAM (apartado 8.2)
#
# Grad-CAM muestra qué zonas de la imagen pesan más en la decisión de la red, a partir de la última capa convolucional. 
# Cada imagen se explica con el modelo del pliegue en el que era de test, reentrenado con la misma semilla; 
# la celda de comprobación verifica que reproduce la probabilidad out-of-fold original (Figura 16).

# %%
# Grad-CAM (1/3): reentrenar el modelo final (D1) en los pliegues de las 9 imágenes de la Figura 15
# Mismo procedimiento y semilla que en predicciones_oof → mismo modelo que hizo esas predicciones.
indices_fig = list(fp[:3]) + list(fn[:3]) + list(ok[:3])
pliegue_de = {}
for i, (tr, te) in enumerate(folds, 1):
    test = set(te)
    for idx in indices_fig:
        if idx in test:
            pliegue_de[idx] = i
pliegues_necesarios = sorted(set(pliegue_de.values()))
print('Pliegues necesarios:', pliegues_necesarios)

for i in pliegues_necesarios:
    ruta = f'modelo_D1_pliegue{i}.keras'
    if os.path.exists(ruta):
        print(f'Pliegue {i}: ya estaba guardado')
        continue
    tr, te = folds[i - 1]
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED + i)
    model = cnn_profunda_bn_dropout()
    model.compile(loss='sparse_categorical_crossentropy',
                  optimizer=Adam(learning_rate=1e-4), metrics=['accuracy'])
    with silenciar_stderr():
        model.fit(X[tr], y[tr], batch_size=32, epochs=25, verbose=0)
    model.save(ruta)
    print(f'Pliegue {i}: entrenado y guardado en {ruta}')
    del model
    gc.collect()

# Cargar todos los modelos guardados
modelos_d1 = {i: keras.models.load_model(f'modelo_D1_pliegue{i}.keras') for i in pliegues_necesarios}

# %%
# Grad-CAM (2/3): mapa de las zonas que más pesan en la decisión de la red
def gradcam(model, img):
    """Devuelve el mapa Grad-CAM (0–1, mismo tamaño que la imagen) de la clase predicha,
    la probabilidad de TUMOR y la clase predicha (0 = TUMOR, 1 = NO TUMOR).
    Pasa la imagen capa a capa (en Keras 3 no se puede cortar un Sequential cargado de disco)."""
    # Posición de la última capa convolucional (la última Activation, tras BatchNorm y ReLU)
    pos = max(i for i, l in enumerate(model.layers) if isinstance(l, layers.Activation))
    x = tf.convert_to_tensor(img[None].astype('float32') / 255.0)     # misma normalización que en el entrenamiento
    with tf.GradientTape() as tape:
        h = x
        for i, capa in enumerate(model.layers):
            h = capa(h, training=False)
            if i == pos:
                mapas = h
                tape.watch(mapas)                                       # gradientes respecto a estos mapas
        prob = h
        c = int(tf.argmax(prob[0]))
        # diferencia de log-probabilidades: evita que el gradiente se anule cuando la red está muy segura
        puntuacion = tf.math.log(prob[:, c] + 1e-12) - tf.math.log(prob[:, 1 - c] + 1e-12)
    grads = tape.gradient(puntuacion, mapas)
    pesos = tf.reduce_mean(grads, axis=(1, 2))                          # importancia de cada filtro
    cam = tf.nn.relu(tf.reduce_sum(mapas * pesos[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], img.shape[:2]).numpy()[..., 0]
    return cam, float(prob[0, 0]), c

# Comprobación: el modelo reentrenado debe dar una probabilidad parecida a la out-of-fold original
for idx in indices_fig:
    _, p, _ = gradcam(modelos_d1[pliegue_de[idx]], imgs[idx])
    print(f'imagen {idx} (pliegue {pliegue_de[idx]}): P(tumor) reentrenado = {p:.3f} | original = {p_tumor[idx]:.3f}')

# %%
# Grad-CAM (3/3) — Figura para la memoria: mismas 9 imágenes que la figura de errores
filas = [('Falsas alarmas (sano → TUMOR)', fp[:3]),
         ('Tumores que se escapan (TUMOR → sano)', fn[:3]),
         ('Tumores bien detectados (referencia)', ok[:3])]

fig, axes = plt.subplots(3, 3, figsize=(9, 10))
for f, (titulo_fila, indices) in enumerate(filas):
    for c, idx in enumerate(indices):
        cam, p, clase = gradcam(modelos_d1[pliegue_de[idx]], imgs[idx])
        ax = axes[f, c]
        ax.imshow(imgs[idx])
        ax.imshow(cam, cmap='jet', alpha=0.4)
        ax.set_xticks([]); ax.set_yticks([])
        pred = 'TUMOR' if clase == 0 else 'NO TUMOR'
        ax.set_title(f'Real: {nombres[y8[idx]]} · Predicho: {pred}\nP(tumor) = {p:.2f}', fontsize=9)
    axes[f, 0].set_ylabel(titulo_fila, fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_gradcam_d1.png', dpi=200, bbox_inches='tight')
plt.show()


# ====================================================================================================
# # PARTE II – DESAFÍO 2: Detección de incoherencias en evaluación por pares

# %%
# ## Cómo usar este notebook (leer antes de ejecutar)
#
# Notebook del **Desafío 2**: predecir el valor (0–3) que un estudiante da a una sección del trabajo de un compañero 
# usando solo el texto de su comentario. Es un problema de **regresión**, evaluado con validación cruzada estratificada de 10 pliegues, 
# **por separado para la actividad 1 y la actividad 2**. Se ejecuta en local (VS Code + WSL2 Ubuntu, Python 3.13, TensorFlow 2.20) 
# con el mismo entorno que el Desafío 1, más `nltk`, `lime` y `wordcloud` (`pip install nltk lime wordcloud`).
#
# **Después de abrir o reiniciar el kernel, ejecuta en este orden** (una celda cada vez, nunca *Run All*):
#
# 1. Imports → 2. `silenciar_stderr` → 3. Cargar el dataset → 4. Exploración → 5. Preprocesamiento del texto → 
# 6. Validación cruzada (`evaluar_cv_d2`) → 7. Las celdas que definen los modelos que se vayan a usar (M1, M2, E3, E4) → 
# 8. Solo el experimento o análisis que toque.
#
# - La primera vez se descarga el CSV y se guarda una copia local (`d2_dcadep_melt_grades.csv.gz`).
# - Los resultados se guardan en `resultados_cv_d2.json` **después de cada pliegue** y las predicciones out-of-fold 
#   en `d2_oof_act<1|2>_<experimento>.npy`. Si el kernel se cae, se repiten los pasos 1–7 y se relanza la misma celda: continúa desde el último pliegue guardado.
# - Si un experimento ya tiene sus 10 pliegues, volver a ejecutar su celda **no entrena nada**: solo imprime el resumen.
# - Todos los ficheros llevan el prefijo `d2_` o el sufijo `_d2` para no mezclarse con los del Desafío 1.
#
# **Qué hay en `resultados_cv_d2.json`**: cada clave es `act1_` o `act2_` + el nombre del experimento, con dos listas de 10 valores (`mae` y `rmse`, uno por pliegue).
#
# | Experimento             | Clave                         | Descripción                                                       |
# |-------------------------|-------------------------------|-------------------------------------------------------------------|
# | Referencia              | `ref_media`                   | Predecir siempre la media del entrenamiento (mejor RMSE trivial)  |
# | Referencia              | `ref_mediana`                 | Predecir siempre la mediana, que es 3 (mejor MAE trivial)         |
# | M1                      | `M1_bow_mlp`                  | Bag-of-Words TF-IDF + red densa de 64 neuronas, pérdida MAE       |
# | M2                      | `M2_lstm`                     | Embedding (64) + LSTM (64), pérdida MAE                           |
# | E1                      | `E1_bow_mlp_mse`              | M1 con pérdida MSE                                                |
# | E2                      | `E2_bow_mlp_sin_negaciones`   | M1 quitando todas las stopwords (también "no", "sin", "más"…)     |
# | E3                      | `E3_conv1d`                   | Embedding (64) + Conv1D (64 filtros de 3), pérdida MAE            |
# | **E4 (modelo final)**   | `E4_bow_bigramas`             | M1 con unigramas + bigramas (5.000 características)               |

# %%
# ## 1. Importar paquetes y configuración

# %%
# Paso 1 — Imports y configuración
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'                 # silenciar mensajes internos de TensorFlow
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'     # gestor de memoria de la GPU (igual que en el Desafío 1)
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from IPython.display import display

tf.get_logger().setLevel('ERROR')
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
print(tf.__version__, tf.config.list_physical_devices('GPU'))

# %%
# Silenciar los mensajes internos de TensorFlow durante el entrenamiento (igual que en el Desafío 1)
import contextlib, sys, time

@contextlib.contextmanager
def silenciar_stderr():
    sys.stderr.flush()
    copia = os.dup(2)
    with open(os.devnull, 'w') as nulo:
        os.dup2(nulo.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(copia, 2)
            os.close(copia)

# %%
# ## 2. Carga y exploración de los datos
#
# Se usan solo las secciones 1–7 (valores de 0 a 3); las notas finales (`grade1`, `grade2`) tienen otra escala 
# y se descartan. Ver memoria, Parte II, apartado 2 (Tabla 9 y Figura 19).

# %%
# Cargar el dataset (y guardar una copia local por si la web no está disponible)
URL_D2 = 'https://www.dlsi.ua.es/~juanra/UA/dataset/dcadep/dcadep_melt_grades.csv.gz'
RUTA_LOCAL_D2 = 'd2_dcadep_melt_grades.csv.gz'

if os.path.exists(RUTA_LOCAL_D2):
    data = pd.read_csv(RUTA_LOCAL_D2, sep='\t', decimal=',')
else:
    data = pd.read_csv(URL_D2, sep='\t', decimal=',')
    data.to_csv(RUTA_LOCAL_D2, sep='\t', decimal=',', index=False)

data.fillna('', inplace=True)                 # feedback en blanco → cadena vacía
data['section'] = data['section'].astype(str)
print(data.shape)
display(data.head())

# %%
# Exploración: solo las secciones 1–7 (valores 0–3), cada actividad por separado
SECCIONES = ['1', '2', '3', '4', '5', '6', '7']
df = data[data['section'].isin(SECCIONES)].copy()
df['value'] = df['value'].astype(float)
df['vacio'] = df['feedback'].str.strip() == ''
df['n_palabras'] = df['feedback'].str.split().str.len()

for act in (1, 2):
    d = df[df.activity == act]
    con_texto = d[~d.vacio]
    print(f'--- Actividad {act}: {len(d)} sugerencias ---')
    print(f'Sin comentario: {100 * d.vacio.mean():.1f} %')
    print(f'Valor medio sin comentario: {d[d.vacio].value.mean():.3f} | con comentario: {con_texto.value.mean():.3f}')
    print(f'Palabras por comentario: mediana {con_texto.n_palabras.median():.0f}, '
          f'percentil 95 {con_texto.n_palabras.quantile(0.95):.0f}, máximo {con_texto.n_palabras.max():.0f}')
    print('Valores redondeados:', d.value.round().value_counts().sort_index().to_dict(), '\n')

# %%
# Figura para la memoria: distribución de los valores por actividad
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
bins = np.arange(0, 3.25, 0.25)
for ax, act in zip(axes, (1, 2)):
    d = df[df.activity == act]
    ax.hist([d[d.vacio].value, d[~d.vacio].value], bins=bins, stacked=True,
            label=['Sin comentario', 'Con comentario'], color=['#bbbbbb', '#2a6fdb'])
    ax.set_title(f'Actividad {act} ({len(d)} sugerencias)')
    ax.set_xlabel('Valor (0–3)')
axes[0].set_ylabel('Número de sugerencias')
axes[0].legend()
plt.tight_layout()
plt.savefig('fig_d2_distribucion_valores.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# Comentarios más frecuentes de cada actividad (para ver cómo aparecen los "vacíos" en la actividad 2)
for act in (1, 2):
    d = df[df.activity == act]
    print(f'--- Actividad {act}: 10 comentarios más repetidos ---')
    top = d.feedback.str.strip().value_counts().head(10)
    for texto, n in top.items():
        media = d[d.feedback.str.strip() == texto].value.mean()
        print(f'{n:5d} veces | valor medio {media:.2f} | "{texto[:60]}"')
    print()

# %%
# ## 3. Preprocesamiento del texto
#
# Minúsculas → tokenización → eliminación de stopwords → stemming (Snowball). De la lista de stopwords de NLTK 
# se **conservan** las negaciones y cuantificadores ("no", "sin", "muy", "más", "poco"…), porque cambian el sentido del comentario. 
# Los comentarios vacíos o solo con puntuación se sustituyen por `xxvacio`. 
# También se guarda una versión que quita todas las stopwords (`texto_nltk`) para el experimento E2. Ver apartado 3.

# %%
# Preprocesamiento del texto: minúsculas → tokenización → stopwords → stemming
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

tokenizer = RegexpTokenizer(r'\w+')          # separa en palabras y quita la puntuación
stemmer = SnowballStemmer('spanish')         # reduce cada palabra a su raíz: "imágenes" → "imagen"

STOP_NLTK = set(stopwords.words('spanish'))
# Palabras que la lista de NLTK considera stopwords pero que cambian el sentido del comentario
# ("no cita las fuentes" ≠ "cita fuentes"). Se conservan.
CONSERVAR = {'no', 'ni', 'sin', 'nada', 'nunca', 'tampoco', 'poco', 'poca', 'pocos', 'pocas',
             'muy', 'más', 'mas', 'menos', 'mucho', 'mucha', 'muchos', 'muchas', 'todo', 'todos', 'todas'}
STOP_D2 = STOP_NLTK - CONSERVAR
print('Stopwords de NLTK que se conservan:', sorted(STOP_NLTK & CONSERVAR))

def preprocesar(texto, stop=STOP_D2):
    """Minúsculas, tokeniza, quita stopwords y aplica stemming.
    Un comentario vacío se sustituye por la palabra especial 'xxvacio' para que el modelo lo vea."""
    tokens = [t for t in tokenizer.tokenize(texto.lower()) if t not in stop]
    if not tokens:
        return 'xxvacio'
    return ' '.join(stemmer.stem(t) for t in tokens)

df['texto'] = df['feedback'].apply(preprocesar)                                   # versión principal
df['texto_nltk'] = df['feedback'].apply(lambda t: preprocesar(t, stop=STOP_NLTK))  # quitando TODAS las stopwords (para comparar)

# %%
# Ejemplos antes y después, y tamaño del vocabulario
ejemplos = df[df.feedback.str.split().str.len().between(4, 12)].sample(6, random_state=1)
for _, r in ejemplos.iterrows():
    print(f'[{r.value:.2f}] {r.feedback}')
    print(f'       → {r.texto}')
    print(f'       → (sin negaciones) {r.texto_nltk}\n')

for act in (1, 2):
    d = df[df.activity == act]
    vocab = set(' '.join(d.texto).split())
    longitudes = d.texto.str.split().str.len()
    print(f'Actividad {act}: vocabulario de {len(vocab)} raíces | '
          f'longitud tras preprocesar: mediana {longitudes.median():.0f}, percentil 95 {longitudes.quantile(0.95):.0f}')

# %%
# ## 4. Validación cruzada y modelos de referencia
#
# Particiones de 10 pliegues estratificadas por el valor redondeado (0, 1, 2, 3), con `random_state=42`, 
# las mismas para todos los modelos (necesario para el test de Wilcoxon). `evaluar_cv_d2` recibe una función 
# `entrenar_y_predecir(textos_train, y_train, textos_test)`, recorta las predicciones a [0, 3] y calcula MAE y RMSE en cada pliegue. 
# Los modelos de referencia ignoran el texto: cualquier red tiene que mejorarlos. Ver apartado 4.

# %%
# Paso 3 — Validación cruzada de 10 pliegues (por actividad) y función de evaluación
from sklearn.model_selection import StratifiedKFold
from sklearn import metrics
import json, gc

SEED_D2 = 42
N_SPLITS_D2 = 10
RUTA_RESULTADOS_D2 = 'resultados_cv_d2.json'

# Datos de cada actividad (en un orden fijo) y sus 10 particiones.
# Se estratifica por el valor redondeado (0, 1, 2, 3) para que todos los pliegues
# tengan la misma proporción de valores bajos, que son pocos.
datos_d2, folds_d2 = {}, {}
for act in (1, 2):
    d = df[df.activity == act].reset_index(drop=True)
    datos_d2[act] = d
    estratos = d.value.round().astype(int)
    folds_d2[act] = list(StratifiedKFold(n_splits=N_SPLITS_D2, shuffle=True,
                                         random_state=SEED_D2).split(d, estratos))
    print(f'Actividad {act}: {len(d)} sugerencias, unas {len(folds_d2[act][0][1])} de test por pliegue')

# Recuperar resultados guardados (si existen)
resultados_d2 = {}
if os.path.exists(RUTA_RESULTADOS_D2):
    with open(RUTA_RESULTADOS_D2) as f:
        resultados_d2 = json.load(f)
for k, v in resultados_d2.items():
    print(f'{k}: {len(v["mae"])}/{N_SPLITS_D2} pliegues')

def guardar_resultados_d2():
    with open(RUTA_RESULTADOS_D2, 'w') as f:
        json.dump(resultados_d2, f, indent=2)

def evaluar_cv_d2(nombre, act, entrenar_y_predecir, columna='texto'):
    """Validación cruzada de 10 pliegues de un modelo sobre la actividad `act`.
    entrenar_y_predecir(textos_train, y_train, textos_test) → predicciones para test.
    Guarda el MAE y el RMSE de cada pliegue en el JSON y las predicciones out-of-fold en un .npy.
    Es reanudable: si se corta, continúa desde el último pliegue guardado."""
    clave = f'act{act}_{nombre}'
    r = resultados_d2.setdefault(clave, {'mae': [], 'rmse': []})
    ruta_oof = f'd2_oof_{clave}.npy'
    d = datos_d2[act]
    oof = np.load(ruta_oof) if os.path.exists(ruta_oof) else np.full(len(d), np.nan)
    hechos = len(r['mae'])

    for i, (tr, te) in enumerate(folds_d2[act], 1):
        if i <= hechos:
            continue                                         # pliegue ya calculado
        keras.backend.clear_session()
        keras.utils.set_random_seed(SEED_D2 + i)             # misma semilla por pliegue → reproducible
        pred = entrenar_y_predecir(d[columna].values[tr], d.value.values[tr], d[columna].values[te])
        pred = np.clip(np.asarray(pred, dtype=float).ravel(), 0, 3)   # el valor real está entre 0 y 3
        y_te = d.value.values[te]
        r['mae'].append(float(metrics.mean_absolute_error(y_te, pred)))
        r['rmse'].append(float(np.sqrt(metrics.mean_squared_error(y_te, pred))))
        oof[te] = pred
        np.save(ruta_oof, oof)
        guardar_resultados_d2()                              # guarda después de CADA pliegue
        print(f'Pliegue {i:2d}: MAE={r["mae"][-1]:.4f}  RMSE={r["rmse"][-1]:.4f}')
        gc.collect()

    print(f'{clave}: MAE = {np.mean(r["mae"]):.4f} ± {np.std(r["mae"]):.4f} | '
          f'RMSE = {np.mean(r["rmse"]):.4f} ± {np.std(r["rmse"]):.4f}\n')
    return r

# %%
# Modelos de referencia (sin red neuronal): predecir siempre la media o la mediana del entrenamiento.
# Cualquier red tiene que mejorarlos para demostrar que aprende algo del texto
# (igual que el "siempre NO TUMOR" del Desafío 1).
def ref_media(textos_tr, y_tr, textos_te):
    return np.full(len(textos_te), y_tr.mean())

def ref_mediana(textos_tr, y_tr, textos_te):
    return np.full(len(textos_te), np.median(y_tr))

for act in (1, 2):
    evaluar_cv_d2('ref_media', act, ref_media)
    evaluar_cv_d2('ref_mediana', act, ref_mediana)

# %%
# ## 5. Modelos base
#
# ### M1: Bag-of-Words (TF-IDF) + red densa
#
# El vocabulario y los pesos TF-IDF se calculan solo con el entrenamiento de cada pliegue. Adam, 
# pérdida MAE (como el ejemplo de partida), lotes de 32, hasta 50 épocas con parada temprana (10 % de validación, paciencia 5). Ver apartado 5.1.

# %%
# Paso 4 — M1: Bag-of-Words (TF-IDF) + red densa (MLP)
def preparar_validacion(y_tr):
    """Baraja el entrenamiento para que el 10 % de validación sea representativo."""
    return np.random.permutation(len(y_tr))

def bow_mlp(textos_tr, y_tr, textos_te, epochs=50, loss='mean_absolute_error'):
    textos_tr = np.asarray(textos_tr, dtype=str)
    textos_te = np.asarray(textos_te, dtype=str)

    # Vocabulario y pesos TF-IDF calculados SOLO con el entrenamiento del pliegue
    vectorizador = layers.TextVectorization(output_mode='tf_idf')
    vectorizador.adapt(textos_tr)
    X_tr = vectorizador(textos_tr).numpy()
    X_te = vectorizador(textos_te).numpy()

    model = keras.Sequential([
        layers.Input(shape=(X_tr.shape[1],)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1),                      # salida lineal: un valor continuo (regresión)
    ])
    model.compile(optimizer='adam', loss=loss)

    orden = preparar_validacion(y_tr)
    parada = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(X_tr[orden], y_tr[orden], epochs=epochs, batch_size=32,
              validation_split=0.1, callbacks=[parada], verbose=0)
    return model.predict(X_te, batch_size=256, verbose=0)

# Comprobación rápida: tamaño de la entrada y número de parámetros con la actividad 1
v = layers.TextVectorization(output_mode='tf_idf')
v.adapt(np.asarray(datos_d2[1].texto.values, dtype=str))
print('Tamaño del vocabulario (entrada de la red):', v.vocabulary_size())

# %%
# M1 en las dos actividades (10 pliegues cada una)
for act in (1, 2):
    evaluar_cv_d2('M1_bow_mlp', act, bow_mlp)

# %%
# ### M2: Embedding + LSTM
#
# Cada comentario se convierte en una secuencia de 30 enteros (una raíz por posición, rellenando con ceros). 
# Embedding de 64 dimensiones que ignora el relleno, LSTM de 64 unidades y Dropout 0,5. Ver apartado 5.2.

# %%
# Paso 5 — M2: Embedding + LSTM (modelo secuencial)
MAXLEN_D2 = 30     # el 95 % de los comentarios tiene 13 raíces o menos tras preprocesar

def lstm_red(textos_tr, y_tr, textos_te, epochs=50, loss='mean_absolute_error', emb=64, unidades=64):
    textos_tr = np.asarray(textos_tr, dtype=str)
    textos_te = np.asarray(textos_te, dtype=str)

    # Cada raíz → un entero (vocabulario SOLO del entrenamiento); se rellena con ceros hasta MAXLEN_D2
    vectorizador = layers.TextVectorization(output_mode='int', output_sequence_length=MAXLEN_D2)
    vectorizador.adapt(textos_tr)
    X_tr = vectorizador(textos_tr).numpy()
    X_te = vectorizador(textos_te).numpy()

    model = keras.Sequential([
        layers.Input(shape=(MAXLEN_D2,), dtype='int64'),
        layers.Embedding(vectorizador.vocabulary_size(), emb, mask_zero=True),  # mask_zero: ignora el relleno
        layers.LSTM(unidades),
        layers.Dropout(0.5),
        layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss=loss)

    orden = preparar_validacion(y_tr)
    parada = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(X_tr[orden], y_tr[orden], epochs=epochs, batch_size=32,
              validation_split=0.1, callbacks=[parada], verbose=0)
    return model.predict(X_te, batch_size=256, verbose=0)

# %%
# M2 en las dos actividades (10 pliegues cada una)
for act in (1, 2):
    inicio = time.time()
    with silenciar_stderr():
        evaluar_cv_d2('M2_lstm', act, lstm_red)
    print(f'Tiempo actividad {act}: {(time.time() - inicio) / 60:.1f} min\n')

# %%
# ## 6. Comparación estadística y gráfica de predicciones
#
# Test de Wilcoxon sobre los 10 pliegues (`zero_method='wilcox'`, `correction=False`, como en el Desafío 1). 
# Unilateral "A < B": la hipótesis es que A tiene menos error; W = 55 significa que A gana en los 10 pliegues. 
# Bilateral "A vs B": solo se contrasta si son distintos. Ver apartado 6 (Tabla 15 y Figura 20).

# %%
# Paso 6 — Tests de Wilcoxon sobre los 10 pliegues (zero_method='wilcox', correction=False, como en el Desafío 1)
from scipy.stats import wilcoxon

def comparar_d2(a, b, act, metrica='mae', bilateral=False):
    """¿Tiene a menos error que b? Unilateral: H1 = el error de b es mayor que el de a.
    W = 55 significa que a gana en los 10 pliegues (igual que en el Desafío 1)."""
    ea = resultados_d2[f'act{act}_{a}'][metrica]
    eb = resultados_d2[f'act{act}_{b}'][metrica]
    alternativa = 'two-sided' if bilateral else 'greater'
    res = wilcoxon(eb, ea, alternative=alternativa, zero_method='wilcox', correction=False)
    gana = sum(x < y for x, y in zip(ea, eb))
    tipo = 'vs' if bilateral else '<'
    sig = 'SÍ significativo' if res.pvalue < 0.05 else 'no significativo'
    print(f'Act {act} | {a} {tipo} {b} [{metrica.upper()}]: W = {res.statistic:.0f}, '
          f'p = {res.pvalue:.5f} → {sig} ({a} gana en {gana}/10 pliegues)')

for act in (1, 2):
    for modelo in ('M1_bow_mlp', 'M2_lstm'):
        comparar_d2(modelo, 'ref_mediana', act, 'mae')     # mejor referencia en MAE
        comparar_d2(modelo, 'ref_media', act, 'rmse')      # mejor referencia en RMSE
    comparar_d2('M1_bow_mlp', 'M2_lstm', act, 'mae', bilateral=True)
    comparar_d2('M1_bow_mlp', 'M2_lstm', act, 'rmse', bilateral=True)
    print()

# %%
# Tabla resumen de todos los experimentos del Desafío 2
filas = {}
for clave, v in resultados_d2.items():
    if len(v['mae']) == N_SPLITS_D2:
        filas[clave] = {'MAE media': np.mean(v['mae']), 'MAE DE': np.std(v['mae']),
                        'RMSE media': np.mean(v['rmse']), 'RMSE DE': np.std(v['rmse'])}
display(pd.DataFrame(filas).T.round(4))

# %%
# Figura para la memoria: predicciones out-of-fold del mejor modelo (M1) frente a los valores reales
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, act in zip(axes, (1, 2)):
    d = datos_d2[act]
    pred = np.load(f'd2_oof_act{act}_M1_bow_mlp.npy')
    grupos = d.value.round().astype(int).values
    cajas = [pred[grupos == k] for k in range(4)]
    ax.boxplot(cajas, positions=range(4), widths=0.5, showfliers=False)
    ax.plot(range(4), range(4), 'r--', lw=1, label='Predicción perfecta')
    ax.plot(range(4), [c.mean() for c in cajas], 'o-', color='#2a6fdb', label='Media de las predicciones')
    for k in range(4):
        ax.text(k, -0.4, f'n = {len(cajas[k])}', ha='center', fontsize=9)
    ax.set_title(f'Actividad {act}')
    ax.set_xticks(range(4))
    ax.set_xlabel('Valor real (redondeado)')
    ax.set_ylim(-0.6, 3.2)
axes[0].set_ylabel('Valor predicho por M1')
axes[0].legend(loc='upper left')
plt.tight_layout()
plt.savefig('fig_d2_pred_vs_real.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# ## 7. Experimentos de mejora (nivel medio)
#
# Cada experimento cambia una sola cosa respecto a M1.
#
# ### E1: pérdida MSE en lugar de MAE
#
# Mejora el RMSE pero empeora el MAE: con MAE la red predice cerca de la mediana (3) y con MSE cerca de la media. Ver apartado 7.1.

# %%
# Paso 7 — E1: M1 con pérdida MSE en lugar de MAE (todo lo demás igual)
def bow_mlp_mse(textos_tr, y_tr, textos_te):
    return bow_mlp(textos_tr, y_tr, textos_te, loss='mse')

for act in (1, 2):
    inicio = time.time()
    with silenciar_stderr():
        evaluar_cv_d2('E1_bow_mlp_mse', act, bow_mlp_mse)
    print(f'Tiempo actividad {act}: {(time.time() - inicio) / 60:.1f} min\n')

# %%
# ### E2: quitar todas las stopwords
#
# Quitar también las negaciones empeora el error: confirma la decisión del preprocesado. Ver apartado 7.2.

# %%
# Paso 7 — E2: M1 quitando TODAS las stopwords de NLTK (sin conservar "no", "sin", "más"...)
for act in (1, 2):
    inicio = time.time()
    with silenciar_stderr():
        evaluar_cv_d2('E2_bow_mlp_sin_negaciones', act, bow_mlp, columna='texto_nltk')
    print(f'Tiempo actividad {act}: {(time.time() - inicio) / 60:.1f} min\n')

# %%
# Wilcoxon de E1 y E2 frente a M1
for act in (1, 2):
    # E1: no hay hipótesis previa sobre qué pérdida es mejor → bilateral
    comparar_d2('M1_bow_mlp', 'E1_bow_mlp_mse', act, 'mae', bilateral=True)
    comparar_d2('M1_bow_mlp', 'E1_bow_mlp_mse', act, 'rmse', bilateral=True)
    # E2: hipótesis = conservar las negaciones reduce el error → unilateral
    comparar_d2('M1_bow_mlp', 'E2_bow_mlp_sin_negaciones', act, 'mae')
    comparar_d2('M1_bow_mlp', 'E2_bow_mlp_sin_negaciones', act, 'rmse')
    print()

# %%
# Figura para la memoria: media de las predicciones según el valor real, con pérdida MAE (M1) y MSE (E1)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, act in zip(axes, (1, 2)):
    grupos = datos_d2[act].value.round().astype(int).values
    for nombre, etiqueta, color in [('M1_bow_mlp', 'M1 · pérdida MAE', '#2a6fdb'),
                                    ('E1_bow_mlp_mse', 'E1 · pérdida MSE', '#e8710a')]:
        pred = np.load(f'd2_oof_act{act}_{nombre}.npy')
        ax.plot(range(4), [pred[grupos == k].mean() for k in range(4)], 'o-', color=color, label=etiqueta)
    ax.plot(range(4), range(4), 'k--', lw=1, label='Predicción perfecta')
    ax.set_title(f'Actividad {act}')
    ax.set_xticks(range(4))
    ax.set_xlabel('Valor real (redondeado)')
axes[0].set_ylabel('Media de las predicciones')
axes[0].legend()
plt.tight_layout()
plt.savefig('fig_d2_mae_vs_mse.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# ### E3: Embedding + Conv1D
#
# Busca patrones locales de 3 palabras seguidas. Es la red más rápida, pero no mejora a M1. Ver apartado 7.3.

# %%
# Paso 7 — E3: Embedding + Conv1D (patrones locales de 3 palabras)
def conv1d_red(textos_tr, y_tr, textos_te, epochs=50, loss='mean_absolute_error', emb=64, filtros=64):
    textos_tr = np.asarray(textos_tr, dtype=str)
    textos_te = np.asarray(textos_te, dtype=str)
    vectorizador = layers.TextVectorization(output_mode='int', output_sequence_length=MAXLEN_D2)
    vectorizador.adapt(textos_tr)
    X_tr = vectorizador(textos_tr).numpy()
    X_te = vectorizador(textos_te).numpy()

    model = keras.Sequential([
        layers.Input(shape=(MAXLEN_D2,), dtype='int64'),
        layers.Embedding(vectorizador.vocabulary_size(), emb),
        layers.Conv1D(filtros, 3, activation='relu', padding='same'),   # ventanas de 3 palabras
        layers.GlobalMaxPooling1D(),                                     # el patrón más fuerte de cada filtro
        layers.Dropout(0.5),
        layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss=loss)

    orden = preparar_validacion(y_tr)
    parada = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(X_tr[orden], y_tr[orden], epochs=epochs, batch_size=32,
              validation_split=0.1, callbacks=[parada], verbose=0)
    return model.predict(X_te, batch_size=256, verbose=0)

for act in (1, 2):
    inicio = time.time()
    with silenciar_stderr():
        evaluar_cv_d2('E3_conv1d', act, conv1d_red)
    print(f'Tiempo actividad {act}: {(time.time() - inicio) / 60:.1f} min\n')

# %%
# Wilcoxon de E3 (Conv1D) frente a M1 y M2 (bilateral: no hay hipótesis previa)
for act in (1, 2):
    for otro in ('M1_bow_mlp', 'M2_lstm'):
        comparar_d2('E3_conv1d', otro, act, 'mae', bilateral=True)
        comparar_d2('E3_conv1d', otro, act, 'rmse', bilateral=True)
    print()

# %%
# ## 8. Análisis de errores (nivel medio)
#
# Casos con el error más grande de M1, error según el tipo de comentario y comprobación de las hipótesis H1–H3 
# (incoherencias reales, negación en el Bag-of-Words y problemas generales copiados en todas las secciones de un trabajo). Ver apartados 8.1 y 8.2.

# %%
# Paso 8 — Análisis de errores del mejor modelo (M1): los casos con el error más grande
pd.set_option('display.max_colwidth', 120)
for act in (1, 2):
    d = datos_d2[act].copy()
    d['pred'] = np.load(f'd2_oof_act{act}_M1_bow_mlp.npy')
    d['error'] = (d.pred - d.value).abs()
    print(f'--- Actividad {act}: los 8 errores más grandes ---')
    display(d.sort_values('error', ascending=False).head(8)[['feedback', 'texto', 'value', 'pred', 'error']].round(2))

# %%
# Figura para la memoria: error de M1 según el tipo de comentario
GENERICOS = {'ok', 'bien', 'correct', 'tod', 'muy', 'perfect', 'ningun', 'sugerent', 'nad',
             'vale', 'genial', 'excelent', 'buen'}

def tipo_comentario(texto):
    if texto == 'xxvacio':
        return 'Vacío'
    if set(texto.split()) <= GENERICOS:
        return 'Aprobación genérica\n(ok, bien, correcto…)'
    return 'Con contenido'

tipos = ['Vacío', 'Aprobación genérica\n(ok, bien, correcto…)', 'Con contenido']
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, act in zip(axes, (1, 2)):
    d = datos_d2[act].copy()
    d['pred'] = np.load(f'd2_oof_act{act}_M1_bow_mlp.npy')
    d['error'] = (d.pred - d.value).abs()
    d['tipo'] = d.texto.apply(tipo_comentario)
    resumen = d.groupby('tipo').agg(n=('error', 'size'), valor_medio=('value', 'mean'),
                                     MAE=('error', 'mean'),
                                     errores_grandes=('error', lambda e: (e > 1.5).sum()))
    resumen = resumen.reindex([t for t in tipos if t in resumen.index])
    resumen['% de los errores > 1,5'] = (100 * resumen.errores_grandes / resumen.errores_grandes.sum()).round(1)
    print(f'--- Actividad {act} ---')
    display(resumen.round(3))
    barras = ax.bar(range(len(resumen)), resumen.MAE, color=['#bbbbbb', '#8fb3ee', '#2a6fdb'][:len(resumen)])
    for b, n in zip(barras, resumen.n):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f'n = {n}', ha='center', fontsize=9)
    ax.set_xticks(range(len(resumen)))
    ax.set_xticklabels(resumen.index, fontsize=9)
    ax.set_title(f'Actividad {act}')
axes[0].set_ylabel('Error absoluto medio de M1')
plt.tight_layout()
plt.savefig('fig_d2_error_por_tipo.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# Comprobar las hipótesis del análisis de errores
d1, d2 = datos_d2[1], datos_d2[2]

# H1: comentarios vacíos con nota 0 en la actividad 1
vacios = d1.texto == 'xxvacio'
print(f'Act 1: {vacios.sum()} comentarios vacíos, de los cuales {(vacios & (d1.value == 0)).sum()} tienen un 0\n')

# H3: el mismo comentario recibe notas distintas
for frase in ['Falta enlace a la página anterior', 'El orden de las páginas no es el correcto.', 'no hay']:
    m = d2.feedback.str.strip() == frase
    print(f'"{frase}": aparece {m.sum()} veces | valores: {sorted(d2.value[m].round(2).tolist())}')

# H2: la negación dentro del Bag-of-Words
print('\n¿"hay" es stopword en NLTK?', 'hay' in STOP_NLTK)
for act in (1, 2):
    d = datos_d2[act]
    tokens = d.texto.str.split()
    con_correct = tokens.apply(lambda t: 'correct' in t)
    con_no = tokens.apply(lambda t: 'no' in t)
    print(f'Act {act}: valor medio con "correct" y sin "no" = {d.value[con_correct & ~con_no].mean():.2f} '
          f'(n = {(con_correct & ~con_no).sum()}) | con "correct" y "no" = {d.value[con_correct & con_no].mean():.2f} '
          f'(n = {(con_correct & con_no).sum()})')

# %%
# ¿Los comentarios repetidos con 0 son del mismo evaluador?
for frase in ['Falta enlace a la página anterior', 'El orden de las páginas no es el correcto.']:
    m = d2.feedback.str.strip() == frase
    print(f'"{frase}"')
    display(d2.loc[m, ['evaluator', 'work', 'section', 'value']])

# %%
# ### E4: bigramas (comprobación de la H2) — modelo final
#
# Añade a M1 las parejas de raíces consecutivas ("no correct"). Mejora el RMSE de forma significativa 
# en las dos actividades sin empeorar el MAE. Ver apartado 8.3.

# %%
# Paso 9 — E4: M1 con unigramas + bigramas (todo lo demás igual que M1)
def bow_mlp_bigramas(textos_tr, y_tr, textos_te, epochs=50, loss='mean_absolute_error', max_tokens=5000):
    textos_tr = np.asarray(textos_tr, dtype=str)
    textos_te = np.asarray(textos_te, dtype=str)

    # ngrams=2: cada raíz suelta y cada pareja de raíces seguidas ("no correct", "falt enlac")
    vectorizador = layers.TextVectorization(output_mode='tf_idf', ngrams=2, max_tokens=max_tokens)
    vectorizador.adapt(textos_tr)
    X_tr = vectorizador(textos_tr).numpy()
    X_te = vectorizador(textos_te).numpy()

    model = keras.Sequential([
        layers.Input(shape=(X_tr.shape[1],)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss=loss)

    orden = preparar_validacion(y_tr)
    parada = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(X_tr[orden], y_tr[orden], epochs=epochs, batch_size=32,
              validation_split=0.1, callbacks=[parada], verbose=0)
    return model.predict(X_te, batch_size=256, verbose=0)

for act in (1, 2):
    inicio = time.time()
    with silenciar_stderr():
        evaluar_cv_d2('E4_bow_bigramas', act, bow_mlp_bigramas)
    print(f'Tiempo actividad {act}: {(time.time() - inicio) / 60:.1f} min\n')

# %%
# Wilcoxon de E4 frente a M1 (unilateral: hipótesis = los bigramas reducen el error)
for act in (1, 2):
    comparar_d2('E4_bow_bigramas', 'M1_bow_mlp', act, 'mae')
    comparar_d2('E4_bow_bigramas', 'M1_bow_mlp', act, 'rmse')

# ¿Mejora justo en los casos de la H2 (comentarios con "no" y "correct")?
print()
for act in (1, 2):
    d = datos_d2[act]
    tokens = d.texto.str.split()
    casos = (tokens.apply(lambda t: 'correct' in t) & tokens.apply(lambda t: 'no' in t)).values
    for nombre in ('M1_bow_mlp', 'E4_bow_bigramas'):
        pred = np.load(f'd2_oof_act{act}_{nombre}.npy')
        mae = np.abs(pred[casos] - d.value.values[casos]).mean()
        print(f'Act {act} | {nombre}: MAE en los {casos.sum()} comentarios con "no" y "correct" = {mae:.3f}')

# %%
# ## 9. Explicabilidad con LIME (nivel medio)
#
# Se entrena M1 con el pliegue 1 de la actividad 2 y se explican cuatro comentarios de su test: LIME quita 
# palabras al azar y mide cuánto cambia la nota predicha. Ver apartado 8.4 (Figura 23).

# %%
# Paso 10 — Explicabilidad (LIME): se entrena M1 con el pliegue 1 de la actividad 2
# y se explican comentarios de su test (que el modelo no ha visto)
from lime.lime_text import LimeTextExplainer

def entrenar_m1(textos_tr, y_tr, epochs=50):
    """Igual que M1, pero devuelve el vectorizador y el modelo entrenados."""
    textos_tr = np.asarray(textos_tr, dtype=str)
    vect = layers.TextVectorization(output_mode='tf_idf')
    vect.adapt(textos_tr)
    X_tr = vect(textos_tr).numpy()
    model = keras.Sequential([
        layers.Input(shape=(X_tr.shape[1],)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mean_absolute_error')
    orden = preparar_validacion(y_tr)
    parada = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(X_tr[orden], y_tr[orden], epochs=epochs, batch_size=32,
              validation_split=0.1, callbacks=[parada], verbose=0)
    return vect, model

ACT_XAI = 2
d_xai = datos_d2[ACT_XAI]
tr_xai, te_xai = folds_d2[ACT_XAI][0]
keras.backend.clear_session()
keras.utils.set_random_seed(SEED_D2 + 1)
with silenciar_stderr():
    vect_xai, modelo_xai = entrenar_m1(d_xai.texto.values[tr_xai], d_xai.value.values[tr_xai])

def predecir_texto_original(textos):
    """Texto original → preprocesado → nota predicha (0–3)."""
    prep = np.asarray([preprocesar(t) for t in textos], dtype=str)
    return np.clip(modelo_xai.predict(vect_xai(prep).numpy(), batch_size=512, verbose=0).ravel(), 0, 3)

def proba_lime(textos):
    """LIME trabaja con 'probabilidades': se usa nota/3 como probabilidad de 'nota alta'."""
    v = predecir_texto_original(textos) / 3
    return np.column_stack([1 - v, v])

# Elegir 4 comentarios de test con longitud razonable
test_xai = d_xai.iloc[te_xai].copy()
with silenciar_stderr():
    test_xai['pred'] = predecir_texto_original(test_xai.feedback.tolist())
test_xai = test_xai[test_xai.feedback.str.split().str.len().between(4, 15)]
tiene = lambda patron: test_xai.texto.str.contains(patron, regex=True)
ejemplos_xai = [
    test_xai[tiene(r'\bno\b') & tiene('correct')].sort_values('value').iloc[0],   # negación (H2)
    test_xai[tiene(r'\bfalt')].sort_values('pred').iloc[0],                       # "falta..."
    test_xai[test_xai.value <= 1].sort_values('pred').iloc[0],                     # nota baja bien detectada
    test_xai[test_xai.value == 3].sort_values('pred', ascending=False).iloc[0],   # nota alta
]
for r in ejemplos_xai:
    print(f'[real {r.value:.2f} | predicho {r.pred:.2f}] {r.feedback}')

# %%
# Figura para la memoria: contribución de cada palabra a la nota predicha (LIME)
explicador = LimeTextExplainer(class_names=['baja', 'alta'], random_state=SEED_D2)
fig, axes = plt.subplots(len(ejemplos_xai), 1, figsize=(9, 2.4 * len(ejemplos_xai)))
with silenciar_stderr():
    for ax, r in zip(axes, ejemplos_xai):
        exp = explicador.explain_instance(r.feedback, proba_lime, num_features=6, num_samples=2000)
        pesos = exp.as_list(label=1)[::-1]
        palabras = [p for p, _ in pesos]
        puntos = [3 * w for _, w in pesos]          # de "probabilidad" a puntos de nota (0–3)
        ax.barh(palabras, puntos, color=['#2a6fdb' if v > 0 else '#c0392b' for v in puntos])
        ax.axvline(0, color='k', lw=0.8)
        ax.set_title(f'"{r.feedback[:75]}"  ·  real {r.value:.2f}  ·  predicho {r.pred:.2f}', fontsize=10)
axes[-1].set_xlabel('Contribución a la nota predicha (puntos). Azul: sube la nota · Rojo: la baja')
plt.tight_layout()
plt.savefig('fig_d2_lime.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# ## Imagen de la portada del Desafío 2 (Figura 18)

# %%
# Imagen para la portada del Desafío 2: nube con las palabras más frecuentes de los comentarios
from wordcloud import WordCloud

texto = ' '.join(df.feedback[df.feedback.str.strip() != '']).lower()
nube = WordCloud(width=1200, height=800, background_color='white', colormap='Blues',
                 stopwords=STOP_NLTK, max_words=150, random_state=42).generate(texto)
plt.figure(figsize=(9, 6))
plt.imshow(nube)
plt.axis('off')
plt.savefig('fig_d2_portada_nube.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.show()

# %%
# ## Conclusión de los experimentos
#
# | Modelo                              | Act. 1 MAE    | Act. 1 RMSE   | Act. 2 MAE    | Act. 2 RMSE   |
# |-------------------------------------|---------------|---------------|---------------|---------------|
# | Referencia: mediana                 | 0,446         | 0,897         | 0,311         | 0,613         |
# | Referencia: media                   | 0,618         | 0,779         | 0,390         | 0,528         |
# | M1: BoW + MLP                       | 0,317         | 0,602         | **0,216**     | 0,394         |
# | M2: Embedding + LSTM                | 0,333         | 0,602         | 0,224         | 0,407         |
# | E1: M1 con pérdida MSE              | 0,403         | **0,577**     | 0,254         | **0,380**     |
# | E2: M1 sin negaciones               | 0,326         | 0,615         | 0,222         | 0,403         |
# | E3: Embedding + Conv1D              | 0,345         | 0,598         | 0,231         | 0,406         |
# | **E4: M1 con bigramas (final)**     | **0,314**     | 0,587         | **0,216**     | **0,380**     |
#
# - Todos los modelos mejoran las referencias en los 10 pliegues: el texto del comentario sí predice la nota.
# - El Bag-of-Words supera o iguala a la LSTM y a la Conv1D: con comentarios de 3 raíces de mediana, importa más qué palabras aparecen que su orden.
# - **Modelo final (E4):** Bag-of-Words con unigramas y bigramas + red densa. Iguala el MAE de M1 y mejora su RMSE de forma significativa en las dos actividades.
