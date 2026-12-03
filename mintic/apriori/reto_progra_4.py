##hola humberto Medina Reto de Programacion 4
import numpy as np, pandas as pd, matplotlib.pyplot as plt
def load_transactions(path):
    tickets = []

    with open(path, encoding="utf-8-sig") as archivo:
        for linea in archivo:
            ticket = set()

            for producto in linea.split(","):
                producto = producto.strip()
                if producto:
                    ticket.add(producto)

            if ticket:
                tickets.append(ticket)

    return tickets

def support(transactions, itemset):
    if not transactions:
        raise ValueError("La lista de transacciones está vacía")

    items = set(itemset)
    total = 0

    for ticket in transactions:
        if items.issubset(ticket):
            total += 1

    return total / len(transactions)

def apriori(transactions, min_support=0.05, max_len=None, verbose=False):
    if not 0 < min_support <= 1:
        raise ValueError("El soporte mínimo debe ser mayor que 0 y máximo 1")
    candidatos = set()
    for ticket in transactions:
        for producto in ticket:
            candidatos.add(frozenset([producto]))

    filas = []
    k = 1
    while candidatos and (max_len is None or k <= max_len):
        frecuentes = set()

        for grupo in candidatos:
            valor = support(transactions, grupo)
            if valor >= min_support:
                frecuentes.add(grupo)
                filas.append([grupo, valor])

        if verbose:
            print(f"k={k}: {len(candidatos)} candidatos, {len(frecuentes)} frecuentes")

        if k == max_len:
            break

        candidatos = set()
        grupos = list(frecuentes)

        for i, primero in enumerate(grupos):
            for segundo in grupos[i + 1:]:
                nuevo = primero | segundo
                if len(nuevo) == k + 1:
                    valido = True
                    for producto in nuevo:
                        if nuevo - {producto} not in frecuentes:
                            valido = False
                            break
                    if valido:
                        candidatos.add(nuevo)
        k += 1

    tabla = pd.DataFrame(filas, columns=["itemsets", "support"])
    return tabla.sort_values("support", ascending=False).reset_index(drop=True)

def plot_itemsets(frequent_itemsets, top_n=10):
    top = frequent_itemsets.sort_values("support", ascending=False).head(top_n)
    nombres = [", ".join(sorted(grupo)) for grupo in top["itemsets"]]

    plt.figure(figsize=(9, 5))
    plt.barh(nombres, top["support"], color="steelblue")
    plt.gca().invert_yaxis()
    plt.xlabel("Soporte (fracción de tickets)")
    plt.title("Grupos de productos con mayor soporte")
    plt.tight_layout()
    plt.show()

