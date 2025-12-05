import argparse

from pipeline.pipeline import run_pipeline
from models.definitions import get_available_models


def parse_args():
    parser = argparse.ArgumentParser(
        description="Proyecto MLEA - Acelerómetros"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="RandomForest",
        help=(
            "Modelo a ejecutar. Opciones: "
            + ", ".join(get_available_models())
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.model)
