# TP2 MNA (Kuramoto-Sivashinsky)

En este trabajo expondremos la implementación de la solución aproximada a las ecuaciones de Kuramoto-Sivashinsky.

## Implementación

Se utilizó MATLAB para la totalidad del proyecto y también se utilizó Google Sheets en conjunto para el análisis de los
datos. Los métodos, `Solver` y `ComparisonMain` corren también en GNU Octave (el CI los prueba ahí); la parte paralela
(`spmd`) necesita el Parallel Computing Toolbox de MATLAB.

## Funcionalidad

Por una parte, está el archivo `SequentialMovementRun.m`, en donde hay ciertas variables que se pueden modificar para cambiar la funcionalidad del código:


* N --> los puntos a discretizar sobre la función
* d_t --> Paso de integración
* q --> orden de los métodos afines (par para el afín simétrico)
* perturbacion --> 0 si no se quiere perturbar al sistema y 1 si se quiere perturbarlo (multiplica x por un único
  factor al azar entre 0,995 y 1,005)
* frames --> la cantidad de frames que se quiere para la graficación de la perturbación
* IntStart, IntFin --> el intervalo de la función a simular
* method --> método a utilizar para la implementación del sistema

Siendo los valores de method los siguientes:
1. Lie Trotter
2. Strang
3. Ruth
4. Neri
5. Affine Symmetric
6. Affine Asymmetric


Por otra parte, se encuentra el archivo `ParallelRun.m` que se utiliza para ejecutar la implementación de métodos afines paralelos y que mantiene los parámetros anteriores con diferencia de method siendo sus valores:

1. Affine Symmetric Parallel
2. Affine Asymmetric Parallel


Por último, `ComparisonMain.m` compara un método con sí mismo a la mitad del paso, para pasos de 0,002 a 0,2, y guarda
el error (la mayor diferencia entre las dos soluciones al tiempo final) en `myFile.txt`. `ComparisonMain(n)` usa solo
los primeros n pasos.

## Correcciones posteriores (2026)

Los pesos de los métodos afines estaban asignados a la cantidad de subpasos equivocada, y los del afín simétrico
resolvían potencias impares de 1/j en vez de pares. Por eso los afines asimétricos tenían orden 1 y los simétricos
orden 2, cualquiera fuera q. Las versiones paralelas tampoco calculaban lo mismo que las seriales. Además,
`ComparisonMain` sumaba el error sobre todos los tiempos guardados, lo que lo medía con un orden menos. Las figuras
de error de los métodos afines del informe (`Informe.pdf` y `results/`) son de antes de estas correcciones.

## Tests

`tests/test_orders.m` mide el orden de cada método en GNU Octave (el CI lo corre en cada push). Desde esta carpeta:
```
python3 tests/emulate_spmd.py . /tmp/emu
octave --no-gui -q -p /tmp/emu tests/test_orders.m
```
El afín simétrico de orden 6 mide un orden de 5,1 a 5,6, no 6. Probablemente se deba a que la parte no lineal se
integra con un paso de RK4, que no es simétrico; los demás métodos alcanzan su orden.

`emulate_spmd.py` reescribe las dos funciones con `spmd` para que corran sin el Parallel Computing Toolbox.
