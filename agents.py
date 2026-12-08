# multistart.py
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import spproblem as spp
import simulador
# import Optimizador
import scipy as sp

# Configuración común a todas las tareas. Cada proceso trabajador tiene su propia copia,
# que rellena _preparar_trabajador al arrancar.
_cfg = None


def _preparar_trabajador(cfg):
    """Se ejecuta UNA vez en cada proceso trabajador, antes de recibir tareas."""
    global _cfg
    _cfg = cfg
    simulador.cargar()          # cada proceso necesita su propia instancia de la FMU


def _tarea(x0):
    """Una tarea: optimiza desde x0 con la configuración común."""
    c = _cfg
    # ↓ ÚNICA línea que depende de tu Optimizador.min: el orden tiene que ser el de su definición
    '''
    return Optimizador.mini(x0, c["nombre_parametro"], c["varref"], c["timeref"], c["salida"],
                           c["h"], c["tol"], c["nmax"], c["r0"])
    '''
    # return sp.optimize.minimize(fun=spp.conj,x0=x0,args=c,method="Nelder-Mead",bounds=[(0,1),(0,1)])
    # jac=spp.jaco: gradiente por sensibilidades (sin esto SLSQP usa diferencias finitas)
    return sp.optimize.minimize(fun=spp.conj,x0=x0,args=c,jac=spp.jaco,method="SLSQP",bounds=[(0,0.1),(0,0.1)])


def puntos_iniciales(rango, n, dim, modo="lineal", semilla=0):
    """Devuelve un array (n, dim): n puntos iniciales, cada uno con dim parámetros.

    rango puede ser (min, max), común a todos los parámetros,
    o una lista con un (min, max) por parámetro: [(min1, max1), (min2, max2)].
    """
    rng = np.random.default_rng(semilla)
    rango = np.asarray(rango, dtype=float)
    if rango.ndim == 1:                       # mismo rango para todos los parámetros
        rango = np.tile(rango, (dim, 1))      # -> forma (dim, 2)
    low, high = rango[:, 0], rango[:, 1]

    if modo == "aleatorio":
        # cada fila es un punto y cada columna un parámetro, todos independientes
        return rng.uniform(low, high, size=(n, dim))

    # 'lineal': n valores equiespaciados por parámetro, barajados de forma
    # independiente en cada columna para no caer siempre en la diagonal beta = delta
    x0s = np.linspace(low, high, n)           # forma (n, dim)
    for j in range(1, dim):
        x0s[:, j] = rng.permutation(x0s[:, j])
    return x0s


def multistart(num_agentes, rango, nombre_parametro, varref, timeref, salida,
               h, tol, nmax, r0, modo="lineal", semilla=0):
    """Lanza Optimizador.min desde num_agentes puntos iniciales en paralelo.

    Devuelve (x0s, resultados): los puntos iniciales y lo que devolvió min() para cada uno.
    Llamar solo desde dentro de un if __name__ == "__main__":
    """
    x0s = puntos_iniciales(rango, num_agentes, len(nombre_parametro), modo, semilla)

    cfg = {"nombre_parametro": nombre_parametro, "varref": varref, "timeref": timeref,"salida": salida}

    nucleos = os.cpu_count() or 2  
    #print(f"Numero de nucleos:{nucleos} ")                     # cpu_count() puede devolver None
    n_procesos = min(num_agentes, max(1, nucleos - 1))

    with ProcessPoolExecutor(max_workers=n_procesos,
                             initializer=_preparar_trabajador,
                             initargs=(cfg,)) as ex:
        resultados = list(ex.map(_tarea, x0s))

    return x0s, resultados