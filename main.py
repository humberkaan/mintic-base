"""Script ejecutor básico del proyecto mintic-base."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from mintic.apriori.reto_progra_4 import load_transactions, apriori
from mintic.apriori.reglas import generate_rules, plot_rules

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
    return pd.read_csv(path)


def ejecutar_reto_3():
    df = load_dataset()
    print(df.head())

    # Usar únicamente las características numéricas.
    data = df.select_dtypes(include="number").copy()

    # Rellenar faltantes y quitar columnas completamente vacías.
    columns = data.columns
    data = impute_missing(data, "median", columns)
    data = data.dropna(axis=1, how="all")

    if data.shape[1] == 0 or len(data) < 2:
        raise ValueError("Necesitas columnas numéricas y al menos dos filas")

    groups = []
    results = []

    for k in range(1, min(8, len(data)) + 1):
        model = create_kmeans(data, n_clusters=k, randomstate=42)
        model = kmeans_fit(model, verbose=False)

        groups.append(k)
        results.append(inertia(model))

    plt.plot(groups, results, marker="o")
    plt.xlabel("Número de clusters")
    plt.ylabel("Inercia")
    plt.title("Método del codo")
    plt.xticks(groups)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("metodo_del_codo.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    ruta = Path(__file__).resolve().parent / "data" / "groceries.csv"
    tickets = load_transactions(ruta)

    # El 2 % exige al menos 197 tickets y permite encontrar compras en conjunto.
    frecuentes = apriori(tickets, min_support=0.02, verbose=True)

    # El consecuente aparece en al menos la mitad de los tickets con el antecedente.
    reglas = generate_rules(frecuentes, min_confidence=0.5)
    print(reglas)
    plot_rules(reglas)
