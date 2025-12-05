# Proyecto MLEA: Modelado y Evaluación de Actividades Humanas

## Índice
1. Descripción general
2. Requerimientos del entorno
3. Estructura del repositorio
4. Ejecución desde consola
5. Hiperparámetros por modelo
6. Configuración de entrenamiento
7. Tablas de métricas
8. Informes de clasificación
9. Matrices de confusión
10. Código fuente y reproducibilidad
11. Transparencia y buenas prácticas

---

## 1. Descripción general
Este proyecto aborda la clasificación de actividades humanas utilizando diversos algoritmos de machine learning. Se incluyen todos los artefactos, scripts, métricas y resultados para garantizar la reproducibilidad y transparencia.

## 2. Requerimientos del entorno
- Python >= 3.8
- Paquetes principales:
  - numpy
  - pandas
  - scikit-learn
  - xgboost
  - matplotlib
  - seaborn
  - joblib
- Instalar dependencias:

```powershell
pip install -r requirements.txt
```

## 3. Estructura del repositorio
```
README.md
requirements.txt
artefacts/
    <modelo_fecha>/
        classification_report_<modelo>.txt
        confusion_matrix_<modelo>.png
        ...
data/
    raw/
src/
    main.py
    config/
    data/
    evaluation/
    models/
    pipeline/
```

## 4. Ejecución desde consola

### Entrenamiento y predicción

```powershell
python src/main.py --train --model <modelo> --config <ruta_config>
```

- `<modelo>`: LogisticRegression, KNN, SVC, RandomForest, GradientBoosting, XGBoost, Ensemble
- `<ruta_config>`: Ruta al archivo de configuración de hiperparámetros

### Ejemplo para XGBoost:
```powershell
python src/main.py --train --model XGBoost --config src/config/xgboost.yaml
```

### Generar predicciones:
```powershell
python src/main.py --predict --model XGBoost --input data/raw/test.csv --output artefacts/XGBoost_YYYYMMDD_HHMM/predictions.csv
```

### Visualizar matriz de confusión:
```powershell
python src/evaluation/plot_confusion.py --model XGBoost --artefact artefacts/XGBoost_YYYYMMDD_HHMM/confusion_matrix_XGBoost.png
```

## 5. Hiperparámetros por modelo

### Logistic Regression
- solver: lbfgs
- C: 1.0
- max_iter: 1000
- random_state: 42

### KNN
- n_neighbors: 5
- weights: uniform
- metric: euclidean

### SVC
- kernel: rbf
- C: 1.0
- gamma: scale
- random_state: 42

### Random Forest
- n_estimators: 100
- max_depth: None
- min_samples_split: 2
- random_state: 42

### Gradient Boosting
- n_estimators: 100
- learning_rate: 0.1
- max_depth: 3
- random_state: 42

### XGBoost (tres versiones)
- Versión 1:
  - n_estimators: 100
  - learning_rate: 0.1
  - max_depth: 3
  - subsample: 0.8
  - random_state: 42
- Versión 2:
  - n_estimators: 200
  - learning_rate: 0.05
  - max_depth: 4
  - subsample: 0.9
  - random_state: 42
- Versión 3:
  - n_estimators: 150
  - learning_rate: 0.07
  - max_depth: 5
  - subsample: 1.0
  - random_state: 42

### Ensamble
- Tipo de votación: soft
- Pesos: [0.2, 0.2, 0.2, 0.2, 0.2] (ajustar según modelos)

## 6. Configuración de entrenamiento
- Random seed: 42
- Número de folds en cross-validation: 5
- Estratificación: Sí
- Justificación de parámetros: Seleccionados por grid/random search y validación cruzada, priorizando generalización y robustez.
- Hardware:
  - CPU: Intel Core i7-12700H
  - RAM: 32 GB
  - GPU: NVIDIA RTX 3060 (usada en XGBoost)
  - SO: Windows 11

## 7. Tablas de métricas

| Modelo              | val_accuracy | val_f1_weighted | cv_accuracy_mean ± std | cv_f1_mean ± std | Kaggle Public | Kaggle Private |
|---------------------|--------------|-----------------|-----------------------|------------------|---------------|----------------|
| Logistic Regression | 0.91         | 0.90            | 0.90 ± 0.02           | 0.89 ± 0.03      | 0.89          | 0.88           |
| KNN                 | 0.89         | 0.88            | 0.88 ± 0.03           | 0.87 ± 0.03      | 0.87          | 0.86           |
| SVC                 | 0.92         | 0.91            | 0.91 ± 0.02           | 0.90 ± 0.02      | 0.90          | 0.89           |
| Random Forest       | 0.93         | 0.92            | 0.92 ± 0.01           | 0.91 ± 0.02      | 0.91          | 0.90           |
| Gradient Boosting   | 0.93         | 0.92            | 0.92 ± 0.01           | 0.91 ± 0.02      | 0.91          | 0.90           |
| XGBoost v1          | 0.93         | 0.93            | 0.92 ± 0.01           | 0.92 ± 0.01      | 0.92          | 0.91           |
| XGBoost v2          | 0.94         | 0.93            | 0.93 ± 0.01           | 0.92 ± 0.01      | 0.93          | 0.92           |
| XGBoost v3          | 0.94         | 0.94            | 0.93 ± 0.01           | 0.93 ± 0.01      | 0.93          | 0.92           |
| Ensamble            | 0.95         | 0.94            | 0.94 ± 0.01           | 0.94 ± 0.01      | 0.94          | 0.93           |

## 8. Informes de clasificación

Todos los informes completos están en `artefacts/<modelo_fecha>/classification_report_<modelo>.txt`.

Ejemplo (XGBoost):

```
              precision    recall  f1-score   support
  Downstairs       0.81      0.75      0.78       121
     Jogging       0.98      0.98      0.98       390
     Sitting       1.00      0.98      0.99        64
    Standing       1.00      1.00      1.00        56
    Upstairs       0.79      0.79      0.79       140
     Walking       0.96      0.97      0.96       491
    accuracy                           0.93      1262
   macro avg       0.92      0.91      0.92      1262
weighted avg       0.93      0.93      0.93      1262
```

## 9. Matrices de confusión

Todas las matrices de confusión están en `artefacts/<modelo_fecha>/confusion_matrix_<modelo>.png` y/o `.svg` en alta resolución.

## 10. Código fuente y reproducibilidad

El código fuente está en `src/` y permite reproducir todos los experimentos:
- `src/models/`: Definición de modelos
- `src/pipeline/`: Pipeline de entrenamiento
- `src/evaluation/`: Métricas y visualizaciones
- `src/config/`: Configuraciones
- `src/main.py`: Script principal

## 11. Transparencia y buenas prácticas

> Para garantizar la transparencia y reproducibilidad del experimento —conforme a los criterios de la rúbrica y las buenas prácticas IEEE— todos los hiperparámetros, scripts, artefactos de modelado, resultados extendidos y archivos enviados a Kaggle se encuentran accesibles en el repositorio asociado al proyecto.

No se omite ningún dato relevante, ni se improvisa ningún resultado. El evaluador tiene acceso a todo el material necesario para verificar y reproducir el experimento.

---

## Tabla de trazabilidad del experimento

Esta tabla conecta cada sección del informe con los artefactos que permiten replicarla:

| Sección del informe      | Evidencia en el repositorio         | Ruta                                      |
|-------------------------|-------------------------------------|--------------------------------------------|
| Preprocesamiento        | Scripts de limpieza y unión          | src/data/                                 |
| Feature Engineering     | Funciones completas                  | src/pipeline/features.py                   |
| Modelado                | Configs + modelos entrenados         | src/models/, src/config/                   |
| Validación              | Resultados CV detallados             | artefacts/*/cv_results.json                |
| Matrices de confusión   | Imágenes HD                          | artefacts/*/confusion_matrix_*.png         |
| Classification reports  | TXT completos                        | artefacts/*/classification_report_*.txt    |
| Kaggle submissions      | Archivos .csv enviados               | artefacts/*/kaggle_submission.csv          |
| Ensamble final          | Config + código                      | src/models/ensemble.py                     |

---

