##Carga groceries.csv con load_transactions. Ejecuta tu apriori con verbose=True y un min_support que elijas (empieza con valores entre 0.01 y 0.05 y justifica tu elección), genera las reglas con un min_confidence que elijas y muestra tu plot_rules.

import pandas as pd
import matplotlib.pyplot as plt
def generate_rules(frequent_itemsets, min_confidence=0.5):
    supports = dict(zip(frequent_itemsets["itemsets"], frequent_itemsets["support"]))
    rows = []

    for group, value in supports.items():
        for left in supports:
            if left < group:
                right = group - left
                confidence = value / supports[left]

                if confidence >= min_confidence:
                    rows.append([left, right, value, confidence])

    return pd.DataFrame(rows, columns=["antecedents", "consequents", "support", "confidence"])


def plot_rules(rules):
    plt.figure(figsize=(7, 4))
    plt.scatter(rules["support"], rules["confidence"], color="steelblue")
    plt.xlabel("Soporte")
    plt.ylabel("Confianza")
    plt.title("Reglas de asociación")
    plt.tight_layout()
    plt.show()
