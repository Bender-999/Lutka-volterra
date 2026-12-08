import numpy as np
import simulador as sm
import identificacion as idf   # "id" pisaba la función id() de Python

# SLSQP llama a conj(x) y a jaco(x) por separado con el MISMO x. Guardo la última simulación
# para no simular dos veces. Es una variable por proceso, así que vale con el multistart.
_cache = {"x": None, "var": None}


def _simular(x, args):
    x = np.asarray(x, dtype=float)
    if _cache["x"] is None or not np.array_equal(_cache["x"], x):
        parametros = dict(zip(args["nombre_parametro"], x))
        _cache["var"] = sm.simular(parametros, args["timeref"], args["salida"])
        _cache["x"] = x.copy()
    return _cache["var"]


def conj(x,args):
    var = _simular(x, args)
    return idf.fobj(args["varref"], args["timeref"], var)


def jaco(x,args):
    var = _simular(x, args)
    return idf.derfobj(args["varref"], args["timeref"], var)
