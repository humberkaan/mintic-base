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

