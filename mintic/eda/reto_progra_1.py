##cola humberto Medina Reto de Programacion 1
import numpy as np, pandas as pd, matplotlib as plt, seaborn # type: ignore
def impute_missing(data, strategy='mean', columns=None):
    resul= data.copy()
    for column in columns:
        values = data[column].dropna().to_numpy()

        if len(values) == 0:
            continue

        if strategy == "mean":
            replacement = np.mean(values)

        elif strategy == "median":
            replacement = np.median(values)

        elif strategy == "mode":
            unique, counts = np.unique(values, return_counts=True)
            replacement = unique[np.argmax(counts)]

        data[column] = data[column].fillna(replacement)

    return data


def detect_outliers(data, method='iqr', threshold=1.5):
    resul = data.copy()
    resul[:] = False
    columns = data.select_dtypes(include="number").columns

    for column in columns:
        values = data[column].dropna().to_numpy()

        if len(values) == 0:
            continue

        if method == "iqr":
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1

            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr

            resul[column] = (data[column] < lower) | (data[column] > upper)

        elif method == "zscore":
            mean = np.mean(values)
            std = np.std(values)

            if std == 0:
                continue

            resul[column] = abs((data[column] - mean) / std) > threshold

    return resul.astype(bool)


def handle_outliers(data, method='iqr',action='trim', threshold=1.5):
    resul = data.copy()

    if action == "trim":
        outliers = detect_outliers(data, method, threshold)
        resul = resul[~outliers.any(axis=1)]

    elif action == "cap":
        columns = data.select_dtypes(include="number").columns

        for column in columns:
            values = data[column].dropna().to_numpy()

            if len(values) == 0:
                continue

            if method == "iqr":
                q1 = np.percentile(values, 25)
                q3 = np.percentile(values, 75)
                iqr = q3 - q1

                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr

            elif method == "zscore":
                mean = np.mean(values)
                std = np.std(values)

                lower = mean - threshold * std
                upper = mean + threshold * std

            else:
                raise ValueError("Usa iqr o zscore")

            resul[column] = resul[column].clip(lower, upper)

    else:
        raise ValueError("Usa trim o cap")

    return resul
def plot_missing(data):
    missing = data.isna().sum()

    plt.bar(missing.index, missing.values)
    plt.xlabel("Columnas")
    plt.ylabel("Cantidad de datos faltantes")
    plt.title("Datos faltantes por columna")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
