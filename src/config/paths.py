from pathlib import Path
import datetime


BASE_DIR = Path(__file__).resolve().parents[2]

# Definos las rutas donde tenemos los datos y raw que es los datos originales
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"

# Carpeta donde se guardarán los resultados
ARTEFACTS_DIR = BASE_DIR / "artefacts"

#creamos la carpeta con mkdir, el parents sirve para crear directorios faltantes, si existe no lanza excepción
ARTEFACTS_DIR.mkdir(parents=True, exist_ok=True)


def create_run_dir(model_name: str) -> Path:
    #Obtenemos la fecha actual, strftime le da el formato deseado
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ARTEFACTS_DIR / f"{model_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
