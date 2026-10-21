# EP2 · Clasificación de personajes de Los Simpsons con CNN

Evaluación Parcial 2 de **DLY0100 Deep Learning** (DuocUC). Clasificador de 18 personajes de Los Simpsons (imágenes de 64×64) con redes convolucionales en Keras.

**Resultado:** el modelo final alcanza **97,42 % de accuracy en el conjunto de test** (IC95 ±1,0 puntos; meta del enunciado: ≥ 85 %), con precision y recall entre 92 % y 100 % en cada personaje.

## Contenido

| Archivo | Descripción |
|---|---|
| `EP2_CNN_Simpsons.ipynb` | Notebook completo (se ejecuta en Google Colab con GPU), con código, salidas, gráficos e interpretación de cada parte |
| `.gitignore` | Excluye el dataset y los modelos entrenados |

El dataset **no** está en el repositorio (≈ 500 MB): se descarga desde los enlaces del enunciado (Alexandre Attia, dataset de personajes de Los Simpsons).

## Estructura del notebook

| Parte | Contenido |
|---|---|
| 1 | Configuración, extracción y carga de los datos |
| 2 | Análisis de los datos: distribución de clases, galería, estadísticas de píxeles, duplicados |
| 3 | Preprocesamiento: normalización, partición 80/20 estratificada, pesos de clase |
| 4 | Línea base con un perceptrón multicapa (MLP) y control del criterio de parada |
| 5 | Primera CNN simple |
| 6 | CNN mejorada, un cambio por vez: batch normalization, bloques VGG y dropout; ablaciones y diagnósticos |
| 7 | Hiperparámetros (tasa de aprendizaje, optimizador, pesos de clase), data augmentation, `ReduceLROnPlateau` y variante residual |
| 8 | Modelo final con su entrenamiento completo, evaluación en test, análisis de errores y conclusiones |

## Resultados principales

| Modelo | Acc. validación | Acc. test |
|---|---|---|
| MLP (Parte 4) | 32,6 % | 35,3 % |
| CNN simple (Parte 5) | 85,2 % | 96,2 % |
| CNN profunda con BN y dropout (Parte 6) | 93,2 % | 97,4 % |
| Referencia de la Parte 7 | 95,4 % | 98,4 % |
| **Modelo final** (augmentation + `ReduceLROnPlateau`) | 94,5 % | **97,4 %** |

Las cifras de test de los modelos anteriores al final son solo informativas: ninguna decisión se tomó con ellas. El modelo final se fijó con una regla definida antes de ver los resultados de la Parte 7 y se evaluó una única vez en test.

Hallazgos principales:
- La convolución es lo que más importa: la CNN simple supera al MLP por unos 53 puntos en validación.
- Dos convoluciones por bloque y batch normalization suben la CNN unos 8 puntos; la batch normalization sola empeoraba la red por inestabilidad con `lr = 1e-3`, no por la técnica en sí.
- Parar el entrenamiento por `val_loss` costó entre 2 y 3,6 puntos de accuracy en la mayoría de las CNN; se vigila `val_accuracy`.
- Tasa de aprendizaje, optimizador y pesos de clase no mejoran de forma concluyente; `ReduceLROnPlateau` estabiliza la meseta de validación.
- Los errores se concentran en personajes pequeños o recortados, ropa atípica y escenas con varios personajes.

## Cómo ejecutarlo

1. Subir `simpsons_train.tar.gz` y `simpsons_test.tar.gz` a Google Drive, en `MyDrive/Varios/EP2_Simpsons` (la ruta se cambia en `RUTA_ENTRADA`, Parte 1).
2. Abrir `EP2_CNN_Simpsons.ipynb` en Colab y activar una GPU (Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4).
3. Ejecutar todas las celdas en orden. Cada modelo entrenado se guarda en `modelos/` dentro de la carpeta de Drive: si Colab se desconecta, al volver a ejecutar se cargan los modelos ya terminados. Para volver a entrenar uno, `FORZAR_REENTRENAR = True`.

Tiempo aproximado desde cero en una GPU T4: 4 horas (la Parte 7 son 12 entrenamientos, unas 3 horas). Con los modelos ya guardados, el notebook corre en pocos minutos.

## Limitaciones

- Un entrenamiento por modelo (salvo la repetición del modelo final): no se midió la variabilidad entre semillas.
- Las cifras de validación basadas en la mejor época son optimistas (≈ 1,5 puntos en promedio); la referencia de desempeño es el test.
- El test contiene al menos dos imágenes repetidas; el análisis de duplicados solo detecta copias exactas.
- Hiperparámetros del optimizador, de la data augmentation y del scheduler sin optimizar.

## Integrante

_Benjamin Valderrama_
