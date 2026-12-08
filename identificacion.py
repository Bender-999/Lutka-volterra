import scipy as sp
import numpy as np

# Variables observadas y sensibilidades, por nombre (las que devuelve simulador.simular).
ESTADOS = ["x", "y"]
# SENS[i][k] = d(estado i)/d(parámetro k), con k en el orden (beta, delta)
SENS = [["xb", "xd"],
        ["yb", "yd"]]


def _pesos(varref, varc):
    """Peso 1/varc_i**2 de cada variable, forma (n_estados, 1) para que broadcastee con (n_estados, N).

    Si no se da varc (o vale 0), el valor característico de cada variable es la media de |varref|
    a lo largo de toda la serie. Antes era el valor inicial, pero los linces empiezan en 4 y llegan
    a ~60, así que su error pesaba ~56 veces más que el de las liebres. La media representa la
    escala de toda la serie y no depende de dónde empiecen los datos.
    Es UN valor por variable porque liebres y linces tienen escalas distintas.
    Tiene que ser el mismo en fobj y en derfobj; si no, derfobj no es el gradiente de fobj.
    """
    escala = np.mean(np.abs(varref), axis=1)
    if varc is None:
        varc = escala
    varc = np.broadcast_to(np.asarray(varc, dtype=float), (varref.shape[0],))
    varc = np.where(varc == 0, escala, varc)
    return (1.0 / varc**2)[:, None]


def fobj(varref,timeref,var,varc=None):
    """J = 1/(tf-t0) * integral( sum_i (r_i/varc_i)^2 ) dt,   r = varref - v."""
    v = np.array([var[n] for n in ESTADOS])          # (n_estados, N)
    r = varref - v
    w = _pesos(varref, varc)
    return sp.integrate.trapezoid(np.sum(w * r**2, axis=0), timeref) / (timeref[-1] - timeref[0])


def derfobj(varref,timeref,var,varc=None):
    """dJ/dp_k = -2/(tf-t0) * integral( sum_i (r_i/varc_i^2) * S_ik ) dt,   S_ik = dv_i/dp_k."""
    v = np.array([var[n] for n in ESTADOS])          # (n_estados, N)
    r = varref - v
    S = np.array([[var[n] for n in fila] for fila in SENS])   # (n_estados, n_param, N)
    w = _pesos(varref, varc)
    # Para cada instante n y parámetro k: sum_i w_i r_i S_ik  ->  (Sᵀ r) instante a instante
    I = -2 * np.einsum("in,ikn->kn", w * r, S)       # (n_param, N)
    return sp.integrate.trapezoid(I, timeref, axis=-1) / (timeref[-1] - timeref[0])

def secdrfobj(varref,timeref,var,S1,T1,varc=None):
        #si no se ha introducido o es 0 la varcaracterística, la defino como la inicial.
    if varc is None:
        varc=varref[0]
        t=2*(S1**2+T1*(var-varref))
    return sp.integrate.trapezoid(t,timeref)/((varc**2)*(timeref[-1]-timeref[0]))

def coef_taylor(resmas,res0,resmenos,h):
    #coeficiendes de la aproximacion de taylor
    b=(resmas - resmenos)/(2*h)
    c=(resmas - 2*res0 + resmenos)/(h**2)
    return b,c

def secdercentrada(derfmas,derfmenos,h):
    return (derfmas-derfmenos)/(2*h)

def secderderecha(derfmas,derf0,h):
    return (derfmas-derf0)/h