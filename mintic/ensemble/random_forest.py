##cola humberto Medina Reto de Programacion 2
import numpy as np, pandas as pd, matplotlib as plt
def bootstrap_sample(X,y,random_state=None):
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(X), size=len(X), replace=True)
    return X[indices], y[indices]

 ## la ia me dijo que necesitaba calcular la entropia esto no lo sabia lo aclaro 
def entropy(y):
    classes, counts = np.unique(y, return_counts=True)
    result = 0

    for count in counts:
        probability = count / len(y)
        result -= probability * np.log2(probability)

    return result
def build_id3_tree(X, y,n_trees=10, random_state=None):
    unique, counts = np.unique(y, return_counts=True)
    majority = unique[np.argmax(counts)]

    if len(unique) == 1:
        return {"class": unique[0]}

    best_column = None
    best_gain = -1
    initial_entropy = entropy(y)
    for column in range(X.shape[1]):
        values = np.unique(X[:, column])

        if len(values) == 1:
            continue

        total = 0

        for value in values:
            rows = X[:, column] == value
            total += (len(y[rows]) / len(y)) * entropy(y[rows])

        gain = initial_entropy - total

        if gain > best_gain:
            best_gain = gain
            best_column = column

    if best_column is None:
        return {"class": majority}

    resul = {
        "column": best_column,
        "majority": majority,
        "branches": {}
    }
    for value in np.unique(X[:, best_column]):
        rows = X[:, best_column] == value
        resul["branches"][value] = build_id3_tree(X[rows], y[rows])

    return resul

def build_random_forest(X, y, n_trees=10, random_state=42) :
    resul = []
    rng = np.random.default_rng(random_state)

    for i in range(n_trees):
        seed = int(rng.integers(0, 1000000000))

        X_sample, y_sample = bootstrap_sample(X, y, seed)

        tree = build_id3_tree(X_sample, y_sample)

        resul.append(tree)

    return resul

def predict_ensemble(trees, X):
    resul = []

    for row in X:
        votes = []

        for tree in trees:
            node = tree

            while "class" not in node:
                column = node["column"]
                value = row[column]

                if value not in node["branches"]:
                    break

                node = node["branches"][value]

            if "class" in node:
                votes.append(node["class"])
            else:
                votes.append(node["majority"])

        unique, counts = np.unique(votes, return_counts=True)
        prediction = unique[np.argmax(counts)]

        resul.append(prediction)

    return np.array(resul)
