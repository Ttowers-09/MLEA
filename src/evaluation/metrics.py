import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import joblib

# como parametros tenemos la instancia del modelo, el nombre del modelo, los atributtos de entrenamiento y las etiquetas, 
# #lista de clases y la carpeta donde se va a guardar
def run_cross_validation(
    model,
    model_name: str,
    X_train_scaled,
    y_train,
    classes: List[str],
    artefacts_dir: str,
) -> Dict:

    #creamos la validacion cruzada estratificada con 5 particiones, shuffle true para mezclar los datos y random state 50 para reproducibilidad
    # la validacion cruzada es para evaluar modelo usando varias diviones del dataset, 4 para entrenar 1 para validar
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=50)
    #la regresion lineal es un metodo de regresion mas no de clasificacion, predice valores continuos
    if model_name == "LinearRegression":
        #obtenemos valores continuos
        y_pred_cv_cont = cross_val_predict(
            model, X_train_scaled, y_train, cv=cv, method="predict"
        )
        #los redondea y convierte a enteros
        y_pred_cv = np.round(y_pred_cv_cont).astype(int)
        #Evita numeros invalidos para las clases
        y_pred_cv = np.clip(y_pred_cv, 0, len(classes) - 1)
    #Aca si van los modelos de clasificacion
    else:
        y_pred_cv = cross_val_predict(
            model, X_train_scaled, y_train, cv=cv
        )

    #medimos la exactitud(Cuantas son ciertas), f1, precision(De todas las que el modelo predijo cuales si eran esa clase) y recall
    acc = accuracy_score(y_train, y_pred_cv)
    #weighted  es para clases desbalanceadas, calcula la metrica por clase y a cada una le da un peso
    f1 = f1_score(y_train, y_pred_cv, average="weighted")
    precision = precision_score(
        y_train, y_pred_cv, average="weighted"
    )
    recall = recall_score(y_train, y_pred_cv, average="weighted")

    #Construlle el diccionario con las metricas
    metrics = {
        "model": model_name,
        "cv_accuracy": acc,
        "cv_f1_weighted": f1,
        "cv_precision_weighted": precision,
        "cv_recall_weighted": recall,
    }

    # Generamos la matriz de confusion (Explicado anteriormente)
    cm = confusion_matrix(y_train, y_pred_cv)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
    )
    plt.title(f"CV Confusion Matrix - {model_name}")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(
        os.path.join(artefacts_dir, f"CV_confusion_{model_name}.png")
    )
    plt.close()

    # guardamos resumen en CSV (solo este modelo)
    pd.DataFrame([metrics]).to_csv(
        os.path.join(artefacts_dir, "cv_results_summary.csv"),
        index=False,
    )

    return metrics

#esta funcion nos servira para entrenar el modelo
#Como parametro recibe el modelo, nombre del modelo, datos y etiquetas de entrenamiento, encoder para codificar clases
#Carpeta donde se guardara los resultados
def train_and_evaluate_on_val(
    model,
    model_name: str,
    X_train_scaled,
    y_train,
    X_val_scaled,
    y_val,
    encoder,
    classes: List[str],
    artefacts_dir: str,
):

    # entrenamiento con los datos a aprender y las etiquetas
    model.fit(X_train_scaled, y_train)

    # predicción en validación
    if model_name == "LinearRegression":
        y_val_pred_cont = model.predict(X_val_scaled)
        y_val_pred = np.round(y_val_pred_cont).astype(int)
        y_val_pred = np.clip(y_val_pred, 0, len(classes) - 1)
    else:
        y_val_pred = model.predict(X_val_scaled)

    acc = accuracy_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred, average="weighted")

    val_metrics = {
        "model": model_name,
        "val_accuracy": acc,
        "val_f1_weighted": f1,
    }

    pd.DataFrame([val_metrics]).to_csv(
        os.path.join(artefacts_dir, "val_results_summary.csv"),
        index=False,
    )

    # classification report (en etiquetas originales)
    rep = classification_report(
        encoder.inverse_transform(y_val),
        encoder.inverse_transform(y_val_pred),
        output_dict=False,
    )
    with open(
        os.path.join(
            artefacts_dir, f"classification_report_{model_name}.txt"
        ),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(f"Classification report - {model_name}\n\n")
        f.write(rep)

    # matriz de confusión
    cm = confusion_matrix(y_val, y_val_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
    )
    plt.title(f"VAL Confusion Matrix - {model_name}")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(
        os.path.join(artefacts_dir, f"VAL_confusion_{model_name}.png")
    )
    plt.close()

    # guardar modelo entrenado
    joblib.dump(
        model,
        os.path.join(artefacts_dir, f"model_{model_name}.joblib"),
    )

    return model, val_metrics
