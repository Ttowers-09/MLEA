import pandas as pd
import numpy as np
from pathlib import Path

from config.paths import DATA_RAW_DIR


def _load_signals(filename: str) -> pd.DataFrame:
    path = DATA_RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    return pd.read_csv(path)


def build_signal_features(filename: str) -> pd.DataFrame:
    """
    Lee un archivo de señales (signals.csv o signals_kaggle.csv)
    y devuelve un DataFrame con features agregadas por user_snippet.
    """

    df = _load_signals(filename)

    # Comprobamos que exista la columna identificadora
    if "user_snippet" not in df.columns:
        raise ValueError(
            "Se esperaba una columna 'user_snippet' en el archivo de señales."
        )

    # Suponemos que todas las columnas numéricas (excepto user_snippet)
    # son las señales de los ejes / sensores
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if "user_snippet" in numeric_cols:
        numeric_cols.remove("user_snippet")

    if len(numeric_cols) == 0:
        raise ValueError(
            "No se encontraron columnas numéricas de señal en el archivo."
        )

    def _features_for_group(g: pd.DataFrame) -> pd.Series:
        # Matriz (T x num_axes)
        arr = g[numeric_cols].values

        # Magnitud del vector (en cada tiempo)
        mag = np.linalg.norm(arr, axis=1)

        feats = {}

        # Estadísticos simples sobre la magnitud
        feats["signal_mag_mean"] = mag.mean()
        feats["signal_mag_std"] = mag.std()
        feats["signal_mag_max"] = mag.max()
        feats["signal_mag_min"] = mag.min()
        feats["signal_mag_rms"] = np.sqrt(np.mean(mag ** 2))

        # Zero-crossings por eje (cuántas veces cambia de signo la señal)
        for col in numeric_cols:
            vals = g[col].values
            # evitamos problemas con ceros exactos
            signs = np.sign(vals)
            signs[signs == 0] = 1
            zero_crossings = np.sum(np.diff(signs) != 0)
            feats[f"{col}__zero_crossings"] = zero_crossings

        # Frecuencia dominante (índice del pico de energía en la FFT de la magnitud)
        mag_centered = mag - mag.mean()
        fft_vals = np.fft.rfft(mag_centered)
        power = np.abs(fft_vals) ** 2

        if power.shape[0] > 1:
            # ignoramos la componente DC (índice 0)
            dom_idx = int(np.argmax(power[1:]) + 1)
        else:
            dom_idx = 0

        feats["signal_mag_domfreq_idx"] = dom_idx

        # ========== NUEVAS FEATURES AVANZADAS ==========
        
        # 1. Energía espectral por eje (útil para diferenciar actividades)
        for col in numeric_cols:
            vals = g[col].values
            vals_centered = vals - vals.mean()
            fft_vals_axis = np.fft.rfft(vals_centered)
            power_axis = np.abs(fft_vals_axis) ** 2
            feats[f"{col}__spectral_energy"] = np.sum(power_axis)
            
            # Entropía espectral (mide complejidad de la señal)
            power_norm = power_axis / (np.sum(power_axis) + 1e-10)
            feats[f"{col}__spectral_entropy"] = -np.sum(
                power_norm * np.log2(power_norm + 1e-10)
            )
        
        # 2. Percentiles por eje (capturan distribución mejor que mean/std)
        for col in numeric_cols:
            vals = g[col].values
            feats[f"{col}__percentile_25"] = np.percentile(vals, 25)
            feats[f"{col}__percentile_75"] = np.percentile(vals, 75)
            feats[f"{col}__iqr"] = feats[f"{col}__percentile_75"] - feats[f"{col}__percentile_25"]
        
        # 3. Ratios entre ejes (crítico para Upstairs vs Downstairs)
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i+1:]:
                std1 = g[col1].std()
                std2 = g[col2].std()
                feats[f"ratio_std_{col1}_{col2}"] = std1 / (std2 + 1e-6)
        
        # 4. Autocorrelación (mide periodicidad - importante para walking vs standing)
        for col in numeric_cols:
            vals = g[col].values
            if len(vals) > 1:
                vals_norm = (vals - vals.mean()) / (vals.std() + 1e-10)
                autocorr = np.correlate(vals_norm, vals_norm, mode='full')
                autocorr = autocorr[len(autocorr)//2:]
                # Primer mínimo local (indica frecuencia de paso)
                if len(autocorr) > 2:
                    feats[f"{col}__autocorr_lag1"] = autocorr[1] / (autocorr[0] + 1e-10)
        
        # 5. Jerk (derivada de aceleración - cambios bruscos)
        for col in numeric_cols:
            vals = g[col].values
            if len(vals) > 1:
                jerk = np.diff(vals)
                feats[f"{col}__jerk_mean"] = np.mean(jerk)
                feats[f"{col}__jerk_std"] = np.std(jerk)
                feats[f"{col}__jerk_max"] = np.max(np.abs(jerk))
        
        # 6. Features específicas para Upstairs/Downstairs
        # Ratio de energía vertical vs horizontal
        if 'z-axis' in numeric_cols:
            z_vals = g['z-axis'].values if 'z-axis' in g.columns else arr[:, numeric_cols.index('z-axis')]
            z_energy = np.sum(z_vals ** 2)
            
            horizontal_energy = 0
            for col in ['x-axis', 'y-axis']:
                if col in numeric_cols:
                    h_vals = g[col].values if col in g.columns else arr[:, numeric_cols.index(col)]
                    horizontal_energy += np.sum(h_vals ** 2)
            
            feats["vertical_horizontal_energy_ratio"] = z_energy / (horizontal_energy + 1e-6)
        
        # 7. Picos de aceleración (número de picos - útil para contar pasos)
        for col in numeric_cols:
            vals = g[col].values
            if len(vals) > 2:
                # Detectar picos locales
                peaks = 0
                for i in range(1, len(vals) - 1):
                    if vals[i] > vals[i-1] and vals[i] > vals[i+1]:
                        peaks += 1
                feats[f"{col}__num_peaks"] = peaks
                feats[f"{col}__peak_frequency"] = peaks / len(vals) if len(vals) > 0 else 0

        return pd.Series(feats)

    features = (
        df.groupby("user_snippet")
        .apply(_features_for_group)
        .reset_index()
    )

    return features
