import simulador as sm
import identificacion as id

def conj(x,args):
    parametros = {args["nombre_parametro"][0]:x[0],args["nombre_parametro"][1]:x[1]}
    salida = args["salida"]
    varref=args["varref"]
    timeref=args["timeref"]

    var = sm.simular(parametros,timeref,salida)
    return id.fobj(varref,timeref,var)

def jaco(x,args):
    varref=args["varref"]
    timeref=args["timeref"]

    return id.derfobj(varref,timeref,x,)