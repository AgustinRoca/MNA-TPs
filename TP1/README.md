# TP1: reconocimiento de caras con PCA y Kernel PCA

Clasifica caras de seis personas con autocaras (PCA) o con Kernel PCA (kernel polinomial de grado 2), y una SVM lineal.
Los autovalores y autovectores se calculan con iteración QR y una descomposición QR por Householder, implementadas a
mano en `Matrix_Handling_Functions.py` y `QR_Householder.py`.

Las fotos están en `fotos/`: una carpeta por persona, con diez imágenes `1.pgm` a `10.pgm` en escala de grises, de 113
píxeles de ancho por 150 de alto. Para agregar una persona alcanza con agregar su carpeta.

## Instalación

Con Python 3 (probado con 3.12):
```
pip install -r requirements.txt
```

## Ejecución

```
python main.py
```
Primero se elige la acción:
* 1, para testear un método. Entrena con las primeras fotos de cada persona, mide la precisión sobre las siguientes
  usando de 1 a 29 autocaras y grafica el error. PCA entrena con las fotos 1 a 3 y testea con las 4 a 10; KPCA entrena
  con las 1 a 6 y testea con las 7 a 10.
* 2, para clasificar una imagen.

Después se elige el método:
* 1, para PCA.
* 2, para KPCA.

Para clasificar una imagen se piden dos datos más:
1. Qué persona se desea clasificar (el nombre de una carpeta de `fotos/`).
2. Qué foto usar (un número del 1 al 10).

Para clasificar, PCA entrena con las fotos 1 a 6 de cada persona y KPCA con las 1 a 4, así que una foto de ese rango ya
la vio en el entrenamiento.

## Tests

Desde esta carpeta, con pytest instalado:
```
python -m pytest tests
```
