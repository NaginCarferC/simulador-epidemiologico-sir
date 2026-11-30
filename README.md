# Simulador epidemiologico SIR con metodos numericos desde cero

Proyecto final de la asignatura Metodos Numericos de la Escuela Profesional de Ingenieria de Sistemas en la Universidad Nacional de San Agustin.

## Integrantes

- Nagin Jazmin Carfer Carpio
- Gabriela Borda Espinoza

## Descripcion general

Este software simula la evolucion de un brote epidemico usando el modelo compartimental SIR. Todo el flujo matematico esta programado desde cero en Python usando NumPy unicamente para manejar arreglos. El sistema trabaja en tres pasos ordenados.

1. Reconstruccion de datos faltantes mediante interpolacion con splines cubicos naturales o polinomios de Newton por tramos.
2. Calibracion de las tasas de contagio beta y recuperacion gamma mediante minimos cuadrados lineales resueltos con eliminacion gaussiana con pivoteo parcial.
3. Simulacion temporal de susceptibles, infectados y recuperados usando el metodo de Runge-Kutta de cuarto orden.

## Estructura del repositorio

- `data` contiene archivos CSV completos, con huecos y sinteticos.
- `docs` guarda los documentos del proyecto, el reporte QA, el articulo IEEE, la presentacion y las figuras reales.
- `src/numerics` incluye `interpolation.py`, `linear_systems.py` y `rk4_solver.py`.
- `src/models` contiene `sir_model.py` con la lectura de archivos, validaciones y calibracion.
- `src/ui` contiene `app.py` con la interfaz grafica en Tkinter y Matplotlib.
- `tests` reune las pruebas automatizadas con `pytest`.
- `main.py` inicia la aplicacion de escritorio.

## Instalacion y ejecucion

Se recomienda usar Python 3.10 o superior. Para instalar las dependencias se ejecuta el siguiente comando.

```bash
pip install -r requirements.txt
```

Para abrir la interfaz grafica se ejecuta el archivo principal.

```bash
python main.py
```

Para correr todas las pruebas unitarias y de integracion se ejecuta el comando siguiente.

```bash
python -m pytest -v
```

## Funcionalidades principales

- Carga de archivos CSV con deteccion automatica de dias faltantes y manejo de errores de formato.
- Ingreso manual de poblaciones iniciales, horizonte de tiempo y paso de integracion.
- Controles deslizantes para simular cuarentena y vacunacion diaria en tiempo real.
- Indicadores clave del brote como pico de infectados, dia del pico, camas estimadas, numero reproductivo basico y RMSE.
- Exportacion de resultados numericos en CSV y graficas en PNG.
