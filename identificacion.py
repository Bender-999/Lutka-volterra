import scipy as sp
import numpy as np

def fobj(varref,timeref,var,varc=None):
    #si no se ha introducido o es 0 la varcaracterística, la defino como la inicial.
    r=varref-var[:2]
    return sp.integrate.trapezoid(np.sum(r**2,axis=0),timeref)/((varc[i]**2)*(timeref[-1]-timeref[0]))


def derfobj(varref,timeref,var,varc=None):
    #si no se ha introducido o es 0 la varcaracterística, la defino como la inicial.
    r=varref-var[:2]
    print(varref.shape, var[:2].shape, r.shape)
    A=np.array([[var[2],var[3]],
                 [var[4],var[5]]])
    A = A.transpose(2,0,1)
    I = 2*np.matmul(A,r)
    if varc is None:
        varc=varref[0]
    return sp.integrate.trapezoid(I,timeref)/((varc**2)*(timeref[-1]-timeref[0]))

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