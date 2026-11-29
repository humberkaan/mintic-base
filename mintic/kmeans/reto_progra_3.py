##cola humberto Medina Reto de Programacion 3
import numpy as np, pandas as pd, matplotlib.pyplot as plt
def euclidean_distance(point1, point2):
    point1 = np.array(point1, dtype=float)
    point2 = np.array(point2, dtype=float)

    resul = np.sqrt(np.sum((point1 - point2) ** 2))

    return resul


def create_kmeans(data, n_clusters=8, max_iter=1000,
                  tol=0.0001, randomstate=None):

    values = data.to_numpy(dtype=float)
    rng = np.random.default_rng(randomstate)
    indices = rng.choice(len(values), size=n_clusters, replace=False)

    resul = {
        "data": values,
        "n_clusters": n_clusters,
        "max_iter": max_iter,
        "tol": tol,
        "centroids": values[indices].copy()
    }

    return resul

def kmeans_fit(kmeans, verbose=True):
    data = kmeans["data"]
    centroids = kmeans["centroids"].copy()
    n_clusters = kmeans["n_clusters"]

    for iteration in range(kmeans["max_iter"]):
        labels = []

        for point in data:
            distances = []

            for centroid in centroids:
                distances.append(euclidean_distance(point, centroid))

            labels.append(np.argmin(distances))

        labels = np.array(labels)
        new_centroids = centroids.copy()

        for group in range(n_clusters):
            points = data[labels == group]

            if len(points) > 0:
                new_centroids[group] = np.mean(points, axis=0)

        change = np.max(
            np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1))
        )

        centroids = new_centroids

        if verbose:
            print("Iteración:", iteration + 1, "Cambio:", change)

        if change <= kmeans["tol"]:
            break
    labels = []

    for point in data:
        distances = []

        for centroid in centroids:
            distances.append(euclidean_distance(point, centroid))

        labels.append(np.argmin(distances))

    kmeans["centroids"] = centroids
    kmeans["labels"] = np.array(labels)

    return kmeans
def inertia(kmeans):
    data = kmeans["data"]
    centroids = kmeans["centroids"]
    labels = kmeans["labels"]

    resul = 0

    for i in range(len(data)):
        group = labels[i]
        distance = euclidean_distance(data[i], centroids[group])
        resul += distance ** 2

    return resul
def elbow(data, min=2, max=8, max_iter=1000,
          tol=0.001, randomstate=None):

    groups = []
    results = []

    for k in range(min, max + 1):
        kmeans = create_kmeans(
            data,
            n_clusters=k,
            max_iter=max_iter,
            tol=tol,
            randomstate=randomstate
        )

        kmeans = kmeans_fit(kmeans, verbose=False)

        groups.append(k)
        results.append(inertia(kmeans))

    plt.plot(groups, results, marker="o")
    plt.xlabel("Cantidad de grupos")
    plt.ylabel("Inercia")
    plt.title("Método del codo")
    plt.xticks(groups)
    plt.show()
