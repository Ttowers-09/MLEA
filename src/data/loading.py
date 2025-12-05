import pandas as pd
from pathlib import Path
from config.paths import DATA_RAW_DIR

#Cargamos los datasets y colocamos menjae de excepcion si algunoi no carga
def _read_csv(filename: str) -> pd.DataFrame:
    path = DATA_RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    return pd.read_csv(path)


def load_metadata() -> pd.DataFrame:
    return _read_csv("metadata.csv")


def load_metadata_test() -> pd.DataFrame:
    return _read_csv("metadata_test.csv")


def load_metadata_kaggle() -> pd.DataFrame:
    return _read_csv("metadata_kaggle.csv")


def load_all_metadata():
    metadata = load_metadata()
    metadata_test = load_metadata_test()
    metadata_kaggle = load_metadata_kaggle()
    return metadata, metadata_test, metadata_kaggle
