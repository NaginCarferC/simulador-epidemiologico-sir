import numpy as np


def rk4_step(f, t, y, h):
    """Ejecuta un paso del metodo Runge-Kutta clasico de cuarto orden.

    Entrada:
        f (callable): funcion derivada f(t, y) que retorna un arreglo de derivadas.
        t (float): tiempo actual.
        y (np.ndarray): vector de estado actual de dimension d.
        h (float): tamaño de paso positivo.
    Salida:
        np.ndarray: vector de estado estimado en t + h.
    Complejidad:
        O(d) por paso mas cuatro evaluaciones de f.
    """
    k1 = np.asarray(f(t, y), dtype=float)
    k2 = np.asarray(f(t + 0.5 * h, y + 0.5 * h * k1), dtype=float)
    k3 = np.asarray(f(t + 0.5 * h, y + 0.5 * h * k2), dtype=float)
    k4 = np.asarray(f(t + h, y + h * k3), dtype=float)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_integrate(f, t0, y0, t_end, h):
    """Integra un sistema de EDO dy/dt = f(t, y) desde t0 hasta t_end con RK4.

    Entrada:
        f (callable): funcion del sistema f(t, y).
        t0 (float): tiempo inicial.
        y0 (array_like): condicion inicial de dimension d.
        t_end (float): tiempo final mayor o igual a t0.
        h (float): tamaño de paso estrictamente positivo.
    Salida:
        tuple: (tiempos, estados) con tiempos de forma (m,) y estados de forma (m, d).
    Complejidad:
        O((t_end - t0) / h * d) en tiempo y memoria.
    """
    if h <= 0.0:
        raise ValueError("El tamaño de paso h debe ser estrictamente mayor que cero.")
    if t_end < t0:
        raise ValueError("El tiempo final debe ser mayor o igual al tiempo inicial.")

    y_curr = np.array(y0, dtype=float, copy=True)
    if y_curr.ndim != 1 or len(y_curr) == 0:
        raise ValueError("El estado inicial y0 debe ser un vector no vacio.")

    if t_end == t0:
        return np.array([float(t0)], dtype=float), y_curr.reshape(1, -1)

    t_list = [float(t0)]
    y_list = [y_curr.copy()]
    t_curr = float(t0)

    span = t_end - t0
    n_exact = span / h
    n_rounded = round(n_exact)

    # Evita un paso residual minusculo por error de punto flotante
    if abs(n_exact - n_rounded) < 1e-9 and n_rounded >= 1:
        for step_idx in range(1, n_rounded + 1):
            step_h = (t_end - t0) / n_rounded
            y_curr = rk4_step(f, t_curr, y_curr, step_h)
            t_curr = t0 + step_idx * step_h
            t_list.append(float(t_curr))
            y_list.append(y_curr.copy())
    else:
        while t_curr + 1e-12 < t_end:
            step_h = min(h, t_end - t_curr)
            y_curr = rk4_step(f, t_curr, y_curr, step_h)
            t_curr = min(t_end, t_curr + step_h)
            t_list.append(float(t_curr))
            y_list.append(y_curr.copy())

    return np.array(t_list, dtype=float), np.vstack(y_list)
