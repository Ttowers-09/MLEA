import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for axis in ["x-axis", "y-axis", "z-axis"]:
        df[f"{axis}__range"] = (
            df[f"{axis}__maximum"] - df[f"{axis}__minimum"]
        )
        df[f"{axis}__abs_mean"] = df[f"{axis}__mean"].abs()
        df[f"{axis}__abs_median"] = df[f"{axis}__median"].abs()

    df["total__sum_values_abs"] = (
        df["x-axis__sum_values"].abs()
        + df["y-axis__sum_values"].abs()
        + df["z-axis__sum_values"].abs()
    )

    df["total__rms"] = np.sqrt(
        df["x-axis__root_mean_square"] ** 2
        + df["y-axis__root_mean_square"] ** 2
        + df["z-axis__root_mean_square"] ** 2
    )


    # 1. Magnitud media del vector (mean)
    df["vector_mean_magnitude"] = np.sqrt(
        df["x-axis__mean"]**2 +
        df["y-axis__mean"]**2 +
        df["z-axis__mean"]**2
    )

    # 2. Magnitud RMS del vector (distinta a total__rms)
    df["vector_rms_magnitude"] = np.sqrt(
        df["x-axis__root_mean_square"]**2 +
        df["y-axis__root_mean_square"]**2 +
        df["z-axis__root_mean_square"]**2
    )

    # 3. Razón de energía entre ejes (muy útil para Upstairs/Downstairs)
    df["ratio_xz_energy"] = (df["x-axis__range"] + 1e-6) / (df["z-axis__range"] + 1e-6)
    df["ratio_yz_energy"] = (df["y-axis__range"] + 1e-6) / (df["z-axis__range"] + 1e-6)

    # 4. Skewness simple por eje (max + min)
    df["skew_x"] = df["x-axis__maximum"] + df["x-axis__minimum"]
    df["skew_y"] = df["y-axis__maximum"] + df["y-axis__minimum"]
    df["skew_z"] = df["z-axis__maximum"] + df["z-axis__minimum"]

    # ======================================================
    return df

#Esta funcion no devuelve nada y como parametro tiene la ruta del artefacto
def basic_eda(metadata: pd.DataFrame, artefacts_dir: str) -> None:
    #Similar al mkdir pero no falla si la ruta ya existe 
    os.makedirs(artefacts_dir, exist_ok=True)


    #Contamos cuantos ejemplos hay por clase y se guarda en un archivo
    counts = metadata["activity"].value_counts()
    counts.to_csv(os.path.join(artefacts_dir, "class_distribution.csv"))

    #Cr4eamos una figura 6 x 4
    plt.figure(figsize=(6, 4))
    #Dibuja la grafica de barras
    sns.barplot(x=counts.index, y=counts.values)
    #Esta rotacion es para que los ejes no queden uno encima del otro
    plt.xticks(rotation=45)
    #Le agregamos titulo
    plt.title("Distribución por clase (metadata)")
    #El layout es para que todo se encapsule bien
    plt.tight_layout()
    #Se guara la figura
    plt.savefig(os.path.join(artefacts_dir, "class_distribution.png"))
    #El close es para no consumir memoria
    plt.close()

    # el metodo describe de pandas hace los calculos de contar, media, minimo maximo para no hacerlo a mano
    metadata.describe().to_csv(
        os.path.join(artefacts_dir, "metadata_describe.csv")
    )

    # Calculamos la matriz de correlacion, se omiten los headers de las clumnas
    corr = metadata.drop(columns=["user_snippet", "activity"]).corr()
    #Se guarda
    corr.to_csv(os.path.join(artefacts_dir, "feature_correlation.csv"))
    # hacemos la grafica la explicacion esta arrriba
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(artefacts_dir, "correlation_matrix.png"))
    plt.close()





#Esta funcion recibe un ,etadata y la carpeta de artefacts
def prepare_datasets(metadata: pd.DataFrame, artefacts_dir: str):

    # X lo que hace es tomar todas las columnas menos User_snippet y activity
    # axis es columna cuando tiene 1 y fila cuando es 0
    X = metadata.drop(["user_snippet", "activity"], axis=1)
    # y toma unicamenye la columna activity
    y = metadata["activity"]

    # LabelEncoder lo que hace es convertir las etiquetas en numeros
    encoder = LabelEncoder()
    # y lo que ghace es tomar la y que es activity y las convierte en numeros
    #Fit_transform es del modulo scikit learn, fit es aprender los parametros del conjunto de entrenamiento y transform es aplicar esos parametros
    y_encoded = encoder.fit_transform(y)
    classes = list(encoder.classes_)

    #guardamos el orden de las clases esto con el fin de saber que numero corresponde a que clase
    pd.Series(classes).to_csv(
        os.path.join(artefacts_dir, "classes_order.csv"),
        index=False
    )

    # test_size quiere decir que deja el 80% para entrenar y 20% para validar
    #random_state es para que siempre que se corra el codigo con el mismo numero de random state se obtenga la misma division
    #stratify es para mantener la proporcion de ckases

    #X_train datos para entrenar los modelos
    #X_val poara validar
    #y_train etiquetas para entrenar
    #y_val etiquetas para validar
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    # Normaliozamos los datos (Explicacion de como funciona arriba)
    scaler = StandardScaler() 
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)


    return (
        X_train_scaled,
        X_val_scaled,
        y_train,
        y_val,
        scaler,
        encoder,
        classes,
        X,
        y_encoded,
    )
