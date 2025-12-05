import os
import numpy as np
import pandas as pd
import joblib

import matplotlib.pyplot as plt
import seaborn as sns
from data.signals_features import build_signal_features


from config.paths import create_run_dir
from data.loading import load_all_metadata
from data.preprocessing import basic_eda, prepare_datasets, add_derived_features
from models.definitions import create_model
from evaluation.metrics import (
    run_cross_validation,
    train_and_evaluate_on_val,
)


def run_pipeline(model_name: str):

    # carpeta propia de esta corrida
    artefacts_dir = create_run_dir(model_name)
    print(f"Carpeta de artefactos: {artefacts_dir}")

    # 1. cargar datos
    metadata, metadata_test, metadata_kaggle = load_all_metadata()
    print("Entrenamiento:", metadata.shape)
    print("Prueba (metadata_test):", metadata_test.shape)

    #NUEEEVO2
    print("\nConstruyendo features de señales (train)...")
    signal_feats_train = build_signal_features("signals.csv")
    print("Features de señales (train):", signal_feats_train.shape)

    print("Construyendo features de señales (kaggle)...")
    signal_feats_kaggle = build_signal_features("signals_kaggle.csv")
    print("Features de señales (kaggle):", signal_feats_kaggle.shape)

    # Unimos estas features a metadata por user_snippet
    metadata = metadata.merge(
        signal_feats_train, on="user_snippet", how="left"
    )
    metadata_kaggle = metadata_kaggle.merge(
        signal_feats_kaggle, on="user_snippet", how="left"
    )

    # Si hubiera algún NaN (por seguridad), lo rellenamos con 0
    metadata = metadata.fillna(0.0)
    metadata_kaggle = metadata_kaggle.fillna(0.0)

    #NUEVOOOOO
    metadata = add_derived_features(metadata)
    metadata_kaggle = add_derived_features(metadata_kaggle)



    # 2. EDA básica
    basic_eda(metadata, str(artefacts_dir))

    # 3. preparación de datos
    (
        X_train_scaled,
        X_val_scaled,
        y_train,
        y_val,
        scaler,
        encoder,
        classes,
        X_full,
        y_full_encoded,
    ) = prepare_datasets(metadata, str(artefacts_dir))

    # guardar scaler y encoder
    joblib.dump(
        scaler, os.path.join(artefacts_dir, "scaler.joblib")
    )
    joblib.dump(
        encoder, os.path.join(artefacts_dir, "label_encoder.joblib")
    )

    # 4. definir modelo
    model = create_model(model_name)

    # 5. validación cruzada
    cv_metrics = run_cross_validation(
        model,
        model_name,
        X_train_scaled,
        y_train,
        classes,
        str(artefacts_dir),
    )
    print("\nResultados CV:", cv_metrics)

    # 6. entrenamiento y evaluación en validación
    trained_model, val_metrics = train_and_evaluate_on_val(
        model,
        model_name,
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        encoder,
        classes,
        str(artefacts_dir),
    )
    print("\nResultados VALIDACIÓN:", val_metrics)



    X_full_scaled = scaler.transform(X_full)

    final_model = create_model(model_name)
    final_model.fit(X_full_scaled, y_full_encoded)



    # 7. feature importances si aplica
    if model_name in ("RandomForest", "GradientBoosting", "XGBoost"):
        try:
            importances = trained_model.feature_importances_
            feat_imp = pd.DataFrame(
                {"feature": X_full.columns, "importance": importances}
            ).sort_values("importance", ascending=False)
            feat_imp.to_csv(
                os.path.join(
                    artefacts_dir,
                    f"feature_importances_{model_name}.csv",
                ),
                index=False,
            )

        

            plt.figure(figsize=(8, 6))
            sns.barplot(
                x="importance",
                y="feature",
                data=feat_imp.head(20),
            )
            plt.title(
                f"Top 20 feature importances - {model_name}"
            )
            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    artefacts_dir,
                    f"feature_importances_{model_name}.png",
                )
            )
            plt.close()
        except Exception as e:
            print(
                "No se pudo extraer feature importances para "
                f"{model_name}: {e}"
            )

    # 8. predicciones para KAGGLE
    X_kaggle = metadata_kaggle.drop(columns=["user_snippet"])
    X_kaggle_scaled = scaler.transform(X_kaggle)

    preds_kaggle_encoded = final_model.predict(X_kaggle_scaled)


    if model_name == "LinearRegression":
        preds_kaggle_encoded = np.round(preds_kaggle_encoded).astype(
            int
        )
        preds_kaggle_encoded = np.clip(
            preds_kaggle_encoded, 0, len(classes) - 1
        )

    preds_kaggle_labels = encoder.inverse_transform(
        preds_kaggle_encoded
    )

    output = pd.DataFrame(
        {
            "user_snippet": metadata_kaggle["user_snippet"],
            "activity": preds_kaggle_labels,
        }
    )

    print("Filas en metadata_kaggle:", len(metadata_kaggle))
    print("Filas en output:", len(output))

    faltan = set(metadata_kaggle["user_snippet"]) - set(output["user_snippet"])
    sobran = set(output["user_snippet"]) - set(metadata_kaggle["user_snippet"])

    print("Faltan en output:", faltan)
    print("Sobran en output:", sobran)

    print("\nFila específica 8054_15 en metadata_kaggle:")
    print(metadata_kaggle[metadata_kaggle["user_snippet"] == "8054_15"])

    out_name = f"predictions_ByteBrain_{model_name}.csv"
    ruta_salida = os.path.join(artefacts_dir, out_name)

    if os.path.exists(ruta_salida):
        try:
            os.remove(ruta_salida)
        except PermissionError:
            print(
                "PermissionError al eliminar archivo previo. "
                "Asegúrate de cerrarlo en Excel."
            )

    output.to_csv(ruta_salida, index=False)
    print(f"\nPredicciones guardadas en: {ruta_salida}")

    print("\nProceso terminado :)")
    print(
        "Puedes revisar los resultados (gráficas, reportes y "
        f"predicciones) en la carpeta:\n{artefacts_dir}"
    )
