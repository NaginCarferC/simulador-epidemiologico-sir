import numpy as np

from src.numerics.linear_systems import thomas_tridiagonal


def _validate_nodes(x, y):
    x_arr = np.array(x, dtype=float, copy=False)
    y_arr = np.array(y, dtype=float, copy=False)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or len(x_arr) != len(y_arr):
        raise ValueError("Los vectores x e y deben ser unidimensionales y de igual longitud.")
    if len(x_arr) < 2:
        raise ValueError("Se necesitan al menos dos puntos para interpolar.")
    if np.any(np.diff(x_arr) <= 0):
        raise ValueError("Los nodos x deben estar estrictamente ordenados de forma creciente.")
    if np.any(np.isnan(x_arr)) or np.any(np.isnan(y_arr)):
        raise ValueError("Los nodos de entrada no pueden contener valores NaN.")
    return x_arr, y_arr


def _find_interval(x_nodes, val):
    n = len(x_nodes)
    if val <= x_nodes[0]:
        return 0
    if val >= x_nodes[-1]:
        return n - 2
    low = 0
    high = n - 2
    while low <= high:
        mid = (low + high) // 2
        if x_nodes[mid] <= val <= x_nodes[mid + 1]:
            return mid
        if val < x_nodes[mid]:
            high = mid - 1
        else:
            low = mid + 1
    return max(0, min(n - 2, low))


def cubic_spline_coefficients(x, y):
    """Calcula los coeficientes de un spline cubico natural por tramos.

    Entrada:
        x (array_like): nodos crecientes de longitud n.
        y (array_like): valores observados de longitud n.
    Salida:
        tuple: cuatro arreglos (a, b, c, d) de longitud n - 1 para cada tramo.
    Complejidad:
        O(n) en tiempo y O(n) en memoria.
    """
    x_arr, y_arr = _validate_nodes(x, y)
    n = len(x_arr)
    h = np.diff(x_arr)
    a = y_arr[:-1].copy()

    if n == 2:
        b = np.array([(y_arr[1] - y_arr[0]) / h[0]], dtype=float)
        c = np.zeros(1, dtype=float)
        d = np.zeros(1, dtype=float)
        return a, b, c, d

    m_inner = n - 2
    lower = h[1:-1] if m_inner > 1 else np.zeros(0, dtype=float)
    diag = 2.0 * (h[:-1] + h[1:])
    upper = h[1:-1] if m_inner > 1 else np.zeros(0, dtype=float)
    rhs = 3.0 * ((y_arr[2:] - y_arr[1:-1]) / h[1:] - (y_arr[1:-1] - y_arr[:-2]) / h[:-1])

    c_full = np.zeros(n, dtype=float)
    c_full[1:-1] = thomas_tridiagonal(lower, diag, upper, rhs)

    b = (y_arr[1:] - y_arr[:-1]) / h - (h / 3.0) * (2.0 * c_full[:-1] + c_full[1:])
    d = (c_full[1:] - c_full[:-1]) / (3.0 * h)
    c = c_full[:-1]
    return a, b, c, d


def evaluate_cubic_spline(x_nodes, coeffs, x_eval):
    """Evalua un spline cubico natural en uno o varios puntos.

    Entrada:
        x_nodes (array_like): nodos originales de longitud n.
        coeffs (tuple): tupla (a, b, c, d) generada por cubic_spline_coefficients.
        x_eval (float or array_like): punto o puntos donde evaluar el spline.
    Salida:
        float or np.ndarray: valor o arreglo de valores interpolados.
    Complejidad:
        O(m * log n) para m puntos de evaluacion.
    """
    x_arr = np.array(x_nodes, dtype=float, copy=False)
    a, b, c, d = coeffs
    scalar_input = np.ndim(x_eval) == 0
    targets = np.atleast_1d(np.array(x_eval, dtype=float))
    result = np.empty(len(targets), dtype=float)

    for idx, val in enumerate(targets):
        i = _find_interval(x_arr, val)
        dx = val - x_arr[i]
        result[idx] = a[i] + b[i] * dx + c[i] * dx * dx + d[i] * dx * dx * dx

    return float(result[0]) if scalar_input else result


def natural_cubic_spline(x, y, x_eval):
    """Ajusta y evalua un spline cubico natural en los puntos x_eval.

    Entrada:
        x (array_like): nodos crecientes de longitud n.
        y (array_like): valores observados de longitud n.
        x_eval (float or array_like): puntos de evaluacion.
    Salida:
        float or np.ndarray: valores interpolados.
    Complejidad:
        O(n + m * log n) en tiempo y O(n + m) en memoria.
    """
    coeffs = cubic_spline_coefficients(x, y)
    return evaluate_cubic_spline(x, coeffs, x_eval)


def newton_divided_differences(x, y):
    """Calcula los coeficientes del polinomio interpolante de Newton.

    Entrada:
        x (array_like): nodos distintos crecientes de longitud n.
        y (array_like): valores observados de longitud n.
    Salida:
        np.ndarray: tabla superior de diferencias divididas de longitud n.
    Complejidad:
        O(n^2) en tiempo y O(n) en memoria.
    """
    x_arr, y_arr = _validate_nodes(x, y)
    n = len(x_arr)
    coef = y_arr.copy()
    for j in range(1, n):
        coef[j:n] = (coef[j:n] - coef[j - 1 : n - 1]) / (x_arr[j:n] - x_arr[0 : n - j])
    return coef


def evaluate_newton_polynomial(x_nodes, coef, x_eval):
    """Evalua el polinomio de Newton mediante esquema anidado de Horner.

    Entrada:
        x_nodes (array_like): nodos usados para construir el polinomio.
        coef (array_like): coeficientes de diferencias divididas.
        x_eval (float or array_like): puntos de evaluacion.
    Salida:
        float or np.ndarray: valores evaluados del polinomio.
    Complejidad:
        O(m * n) para m puntos y grado n - 1.
    """
    x_arr = np.array(x_nodes, dtype=float, copy=False)
    scalar_input = np.ndim(x_eval) == 0
    targets = np.atleast_1d(np.array(x_eval, dtype=float))
    n = len(coef)
    result = np.full(len(targets), float(coef[n - 1]), dtype=float)
    for k in range(n - 2, -1, -1):
        result = result * (targets - x_arr[k]) + coef[k]
    return float(result[0]) if scalar_input else result


def lagrange_interpolate(x, y, x_eval):
    """Evalua el polinomio interpolante de Lagrange en los puntos x_eval.

    Entrada:
        x (array_like): nodos crecientes de longitud n.
        y (array_like): valores observados de longitud n.
        x_eval (float or array_like): puntos de evaluacion.
    Salida:
        float or np.ndarray: valores interpolados.
    Complejidad:
        O(m * n^2) para m puntos y n nodos.
    """
    x_arr, y_arr = _validate_nodes(x, y)
    scalar_input = np.ndim(x_eval) == 0
    targets = np.atleast_1d(np.array(x_eval, dtype=float))
    n = len(x_arr)
    result = np.zeros(len(targets), dtype=float)

    for i in range(n):
        basis = np.ones(len(targets), dtype=float)
        for j in range(n):
            if i != j:
                basis *= (targets - x_arr[j]) / (x_arr[i] - x_arr[j])
        result += y_arr[i] * basis

    return float(result[0]) if scalar_input else result


def piecewise_newton_interpolate(x, y, x_eval, degree=3):
    """Interpola localmente con polinomios de Newton sobre ventanas cercanas.

    Entrada:
        x (array_like): nodos crecientes de longitud n.
        y (array_like): valores observados de longitud n.
        x_eval (float or array_like): puntos de evaluacion.
        degree (int): grado maximo del polinomio local.
    Salida:
        float or np.ndarray: valores interpolados localmente.
    Complejidad:
        O(m * degree^2) en tiempo y O(degree) en memoria auxiliar.
    """
    x_arr, y_arr = _validate_nodes(x, y)
    n = len(x_arr)
    window = min(n, max(2, degree + 1))
    scalar_input = np.ndim(x_eval) == 0
    targets = np.atleast_1d(np.array(x_eval, dtype=float))
    result = np.empty(len(targets), dtype=float)

    for idx, val in enumerate(targets):
        pos = _find_interval(x_arr, val)
        start = max(0, pos - window // 2 + 1)
        if start + window > n:
            start = n - window
        end = start + window
        coef = newton_divided_differences(x_arr[start:end], y_arr[start:end])
        result[idx] = evaluate_newton_polynomial(x_arr[start:end], coef, val)

    return float(result[0]) if scalar_input else result


def reconstruct_series(t_all, values, method="spline"):
    """Reconstruye valores faltantes marcados como NaN en una serie temporal.

    Entrada:
        t_all (array_like): instantes de tiempo ordenados.
        values (array_like): serie con posibles valores NaN.
        method (str): metodo de interpolacion, spline o newton.
    Salida:
        tuple: (serie_completa, mascara_interpolados) como arreglos de numpy.
    Complejidad:
        O(n) con spline cubico o O(n * degree^2) con Newton por tramos.
    """
    t_arr = np.array(t_all, dtype=float, copy=False)
    v_arr = np.array(values, dtype=float, copy=True)
    if t_arr.ndim != 1 or v_arr.ndim != 1 or len(t_arr) != len(v_arr):
        raise ValueError("Los arreglos de tiempo y valores deben tener la misma longitud.")
    if np.any(np.diff(t_arr) <= 0):
        raise ValueError("Los tiempos deben estar en orden creciente.")

    missing_mask = np.isnan(v_arr)
    valid_mask = ~missing_mask
    if int(np.sum(valid_mask)) < 2:
        raise ValueError("Se requieren al menos dos datos validos para reconstruir la serie.")

    if not np.any(missing_mask):
        return v_arr, missing_mask

    t_valid = t_arr[valid_mask]
    y_valid = v_arr[valid_mask]
    t_missing = t_arr[missing_mask]

    if method == "spline":
        filled = natural_cubic_spline(t_valid, y_valid, t_missing)
    elif method == "newton":
        filled = piecewise_newton_interpolate(t_valid, y_valid, t_missing, degree=3)
    else:
        raise ValueError("Metodo de interpolacion no soportado. Use spline o newton.")

    v_arr[missing_mask] = filled
    return v_arr, missing_mask
