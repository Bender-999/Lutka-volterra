import fmpy
import numpy as np
import config

_md = None
_fmu = None

def cargar():
    #lee la descripcion descripcion e instancia la FMU.Una vez por ejecución
    global _fmu, _md
    _md = fmpy.read_model_description(config.UNZIP)
    _fmu=fmpy.instantiate_fmu(unzipdir=config.UNZIP,model_description=_md,fmi_type="ModelExchange")

def simular(parametros: dict, t: np.ndarray, salida: str) -> np.ndarray:
    
    """Simula la FMU y devuelve una variable en los instantes pedidos.

    Parameters
    ----------
    parametros : dict
        Parámetros del modelo, p. ej. {"Cd": 0.5}.
    t : np.ndarray
        Instantes [s] donde se quiere la salida. Equiespaciados, empezando en 0.
    salida : str
        Nombre de la variable del modelo a devolver, p. ej. "Theta".

    Returns
    -------
    dict[str, np.ndarray]
        {nombre: valores en cada instante de `t`} para cada nombre de `salida`.
    """
    param_fis={"alfa":1.0,"gamma":0.5}
    parametros_n ={**parametros,**param_fis}
    # Reinicio la simulacion antes de volver a simularla
    _fmu.reset()
    # Simula con los parametros dados, y salidas dadas, en el tiempo especificado
    res = fmpy.simulate_fmu(filename=config.UNZIP,model_description=_md,fmu_instance=_fmu,start_values=parametros_n,
                            start_time=t[0],stop_time=t[-1],output=salida,relative_tolerance=1e-8,
                            output_interval=t[1]-t[0])
    # `res` es un structured array de numpy: una FILA por instante y un CAMPO por variable
    # ("time", "x", ...). Por eso se accede por nombre (res["x"]) y no por posición (res[0]
    # sería el primer instante con todas las variables).
    # Interpolo cada salida en los instantes pedidos usando el tiempo REAL de la simulación
    # (res["time"]), por si el solver ha devuelto puntos de más (eventos, etc.).
    return {i: np.interp(t, res["time"], res[i]) for i in salida}

def cerrar():
    # Libera la .dll
    _fmu.freeInstance()




#Pruebas de las funciones
if __name__=="__main__":
    import generarfmu as gfmu
    import time as tm
    import matplotlib.pyplot as plt 
    gfmu.asegurar_fmu()
    cargar()
    t = np.linspace(0,20,21)
    Betas = [0.03,0.06]
    salida = ["x","y"]
    for beta in Betas:
        parametro={"beta":beta,"delta":0.016}
        start = tm.perf_counter()
        x = simular(parametro,t,salida)["x"]
        end = tm.perf_counter()
        elapsed=end-start
        print(f"Simulación con beta={beta}, ha tardado en simular={elapsed} segundos")
        plt.plot(t,x,label=f"beta={beta}")
        plt.legend()
        
    plt.show()
    cerrar()
    