import time
import numpy as np
import scipy as sp
import pandas as pd
import simulador
import generarfmu
import agents

# --- Problema ---
parametros = ["beta","delta"]
salida = ["x","y"]

# --- Optimizador ---
h = 1e-4          # paso de las diferencias finitas
tol = 1e-8        # se para cuando el paso es menor que tol*(1+|Cd|)
nitermax = 70
r0 = 0.25          # radio inicial de la region de confianza

# --- Multistart ---
num_agentes = 8
rango = [(0.001,0.01),(0.001,0.01)]


if __name__ == "__main__":
    generarfmu.asegurar_fmu()
    simulador.cargar()
    df = pd.read_excel("Data_observations.xlsx")
    #print(df.head())

    timeref = df["Year"].to_numpy()-1900
    xref = df["Hare (xobs​, ×10^3)"].to_numpy()
    yref= df["Lynx (yobs​, ×10^3)"].to_numpy()

    t0 = time.perf_counter()
    x0s, resultados = agents.multistart(
        num_agentes=num_agentes, rango=rango,
        nombre_parametro=parametros, varref=np.array([xref,yref]), timeref=timeref, salida=salida,
        h=h, tol=tol, nmax=nitermax, r0=r0, modo="aleatorio")
    print(f"Tiempo total: {time.perf_counter() - t0:.1f} s")

    for x0, res in zip(x0s, resultados):
        beta_final, delta_final = res.x          # mismo orden que `parametros`
        print(f"x0 = ({x0[0]:.4f}, {x0[1]:.4f})  ->  beta = {beta_final:.5f}, "
              f"delta = {delta_final:.5f},  J = {res.fun:.4g},  converge: {res.success}")

    simulador.cerrar()