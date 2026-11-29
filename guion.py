import time
import numpy as np
import scipy as sp
import pandas as pd
import simulador
import generarfmu
import agents
import identificacion

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# --- Problema ---
parametros = ["beta","delta",]
salida = ["x","y"]

# --- Optimizador ---
h = 1e-4          # paso de las diferencias finitas
tol = 1e-8        # se para cuando el paso es menor que tol*(1+|Cd|)
nitermax = 70
r0 = 0.25          # radio inicial de la region de confianza

# --- Multistart ---
num_agentes = 8
rango = (10, 30.0)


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
    print(f"x0s:{x0s},resultados:{resultados}")
    for x0, (delta_final,beta_final) in zip(x0s, resultados):
        print(f"x0 = {x0:.3f}  ->  delta: {delta_final}, beta: {beta_final}")

        #plt.semilogy(residuo)
        # plt.plot(residuo)
        # plt.xlabel("Iteración")
        # plt.ylabel("Residuo")



    """    
    cds_finales = [r[0] for r in resultados]

    print(f"Media de valores fianles = {sp.stats.trim_mean(cds_finales,0.2)}")
    print(f"Desviación típica de valores finales={np.std(cds_finales)}")
    
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.show()
    Cd=np.linspace(0.1,2,101)
    fobj=np.zeros(len(Cd))

    for i in range(len(Cd)):
        var1 =simulador.simular({"Cd":Cd[i]},timeref,salida)[0]
        fobj[i]=identificacion.fobj(thetaref,timeref,var1)
    plt.plot(Cd,fobj)
    plt.show()
    """
    simulador.cerrar()