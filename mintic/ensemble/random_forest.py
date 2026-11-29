##cola humberto Medina Reto de Programacion 2
import numpy as np, pandas as pd, matplotlib as plt
def bootstrap_sample(X,y,random_state=None):
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(X), size=len(X), replace=True)
    return X[indices], y[indices]
