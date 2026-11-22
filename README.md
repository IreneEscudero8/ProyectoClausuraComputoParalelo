# Proyecto Clausura: bolsa de palabras con MPI

Cómputo Paralelo y en la Nube, ITAM. Profesor: Dr. J. Octavio Gutiérrez García.
Equipo: Irene Escudero y Marcio Tellez. Entrega: 1 de diciembre de 2026.

El programa baja k libros de Project Gutenberg, cuenta las palabras de cada uno y guarda la matriz
(un renglón por libro, una columna por palabra) en un CSV. Tiene una versión serial y una versión
paralela con MPI, compara que den la misma matriz e imprime el speed-up. Las palabras se separan igual
que en el notebook del curso (`CountVectorizer` de sklearn).

## Documentación

Los dos documentos están en `para_subir_a_drive/` (formato .docx):

- `doc1_codigo.docx`: descripción del código y de las estrategias de paralelización.
- `doc2_eval.docx`: evaluación experimental de desempeño.

## Archivos

| Archivo | Qué es |
|---|---|
| `bolsa_palabras.cpp` | Programa completo (descarga, serial, MPI, CSV) |
| `urls_k3.txt`, `urls_shakespeare.txt` (k=6), `urls_k12.txt`, `urls_k18.txt` | Listas de URLs de ejemplo |
| `paso1.ps1` / `paso1.bat` | Revisa el equipo, compila, hace pruebas con 1, 2, 4 y 8 procesos y valida contra sklearn |
| `paso2.ps1` | Corre el experimento completo (60 ejecuciones) |
| `scripts/validar_sklearn.py` | Compara el CSV contra `CountVectorizer` |
| `scripts/figuras.py` | Genera las figuras a partir de `resultados/` |
| `resultados/` | Hardware, corridas, validación y resúmenes |
| `imagenes/` | Figuras de la evaluación |

## Compilar y ejecutar (Windows con MS-MPI y g++ de MSYS2)

```
g++ -O2 -std=c++17 bolsa_palabras.cpp -o bolsa_palabras.exe -I "C:\Computo\MPI_SDK\Include" -L "C:\Computo\MPI_SDK\Lib\x64" -lmsmpi
mpiexec -n 4 bolsa_palabras.exe urls_shakespeare.txt matriz.csv 7
```

Las rutas del SDK de MS-MPI dependen de cada computadora; hay que cambiarlas si están en otro lugar.
En Linux: `mpicxx -O2 -std=c++17 bolsa_palabras.cpp -o bolsa_palabras` y `mpiexec -n 4 ./bolsa_palabras urls_shakespeare.txt matriz.csv 7`.

Argumentos: `<urls.txt> <salida.csv> [repeticiones] [--sin-descarga]`. El archivo de URLs lleva una línea por libro:
`<url> [nombre]`. Con `--sin-descarga` no se vuelven a bajar los libros que ya están en `libros/`.
Con la variable de entorno `BOLSA_PERFIL=1` se imprime el tiempo de cada fase.

Para repetir todo el experimento: `powershell -ExecutionPolicy Bypass -File .\paso2.ps1`.
Para validar contra sklearn hace falta Python con `scikit-learn` y `pandas` (`py scripts/validar_sklearn.py`).

## Resultados (laptop i7-10610U, 4 núcleos / 8 hilos, Windows 11, MS-MPI)

Speed-up mediano de 3 corridas (serial / paralelo):

| Libros (k) | MB | q=1 | q=2 | q=4 | q=8 | q=16 |
|---|---|---|---|---|---|---|
| 3 | 0.45 | 0.96 | 1.50 | 1.66 | 1.71 | 0.04 |
| 6 | 0.87 | 0.95 | 1.65 | 1.87 | 1.85 | 0.06 |
| 12 | 1.55 | 0.92 | 1.72 | 2.08 | 2.39 | 0.10 |
| 18 | 2.43 | 1.00 | 1.56 | 2.30 | 2.78 | 0.15 |

Con 2, 4 y 8 procesos se supera la meta de 1.2. Con 16 procesos (más que los 8 procesadores lógicos) el programa se vuelve
mucho más lento; el detalle está en el documento de evaluación. La matriz es idéntica a la de sklearn
(`resultados/validacion_sklearn.txt`).
