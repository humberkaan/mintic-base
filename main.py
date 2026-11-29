"""Script ejecutor básico del proyecto mintic-base."""
import pandas as pd

from mintic.eda.reto_progra_1 import (
    impute_missing,
    detect_outliers,
    handle_outliers,
    plot_missing
)
from mintic.ensemble.random_forest import (
    bootstrap_sample,
    build_id3_tree,
    build_random_forest,
    predict_ensemble
)
from mintic.kmeans.reto_progra_3 import (
    create_kmeans,
    kmeans_fit,
    inertia,
    elbow
)
DATASET_PATH = "data/sample_dataset.csv"


def load_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """Carga el dataset de prueba desde data/ usando pandas."""
    return pd.read_csv(path)


if __name__ == "__main__":
    df = load_dataset()
    print(df.head())
    