import numpy as np


class SingularMatrixError(ValueError):
    """Error lanzado cuando una matriz es singular o casi singular."""


def gaussian_elimination(A, b, tol=1e-12):
    """Resuelve Ax = b mediante eliminacion gaussiana con pivoteo parcial.

    Entrada:
        A (array_like): matriz cuadrada de coeficientes de tamaño n x n.
        b (array_like): vector de terminos independientes de tamaño n.
        tol (float): tolerancia minima para detectar pivotes nulos.
    Salida:
        np.ndarray: vector solucion x de tamaño n.
    Complejidad:
        O(n^3) en tiempo y O(n^2) en memoria.
    """
    M = np.array(A, dtype=float, copy=True)
    rhs = np.array(b, dtype=float, copy=True)

    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("La matriz A debe ser cuadrada.")
    n = M.shape[0]
    if n == 0:
        raise ValueError("La matriz A no puede estar vacia.")
    if rhs.ndim != 1 or rhs.shape[0] != n:
        raise ValueError("El vector b debe tener la misma dimension que A.")

    for k in range(n - 1):
        # Pivoteo parcial para reducir el error de redondeo
        pivot_row = k + int(np.argmax(np.abs(M[k:, k])))
        if abs(M[pivot_row, k]) <= tol:
            raise SingularMatrixError("La matriz es singular y no tiene solucion unica.")
        if pivot_row != k:
            M[[k, pivot_row]] = M[[pivot_row, k]]
            rhs[[k, pivot_row]] = rhs[[pivot_row, k]]

        for i in range(k + 1, n):
            factor = M[i, k] / M[k, k]
            M[i, k] = 0.0
            M[i, k + 1 :] -= factor * M[k, k + 1 :]
            rhs[i] -= factor * rhs[k]

    if abs(M[n - 1, n - 1]) <= tol:
        raise SingularMatrixError("La matriz es singular y no tiene solucion unica.")

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        suma = float(np.dot(M[i, i + 1 :], x[i + 1 :]))
        x[i] = (rhs[i] - suma) / M[i, i]
    return x


def lu_factorization(A, tol=1e-12):
    """Calcula la factorizacion PA = LU con pivoteo parcial.

    Entrada:
        A (array_like): matriz cuadrada de tamaño n x n.
        tol (float): tolerancia minima para detectar pivotes nulos.
    Salida:
        tuple: matrices (P, L, U) como arreglos de numpy de tamaño n x n.
    Complejidad:
        O(n^3) en tiempo y O(n^2) en memoria.
    """
    U = np.array(A, dtype=float, copy=True)
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError("La matriz A debe ser cuadrada.")
    n = U.shape[0]
    if n == 0:
        raise ValueError("La matriz A no puede estar vacia.")

    L = np.eye(n, dtype=float)
    P = np.eye(n, dtype=float)

    for k in range(n - 1):
        pivot_row = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[pivot_row, k]) <= tol:
            raise SingularMatrixError("La matriz es singular durante la factorizacion LU.")
        if pivot_row != k:
            U[[k, pivot_row]] = U[[pivot_row, k]]
            P[[k, pivot_row]] = P[[pivot_row, k]]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            U[i, k] = 0.0
            U[i, k + 1 :] -= factor * U[k, k + 1 :]

    if abs(U[n - 1, n - 1]) <= tol:
        raise SingularMatrixError("La matriz es singular durante la factorizacion LU.")

    return P, L, U


def solve_lu(A, b, tol=1e-12):
    """Resuelve Ax = b usando factorizacion LU con pivoteo parcial.

    Entrada:
        A (array_like): matriz cuadrada de tamaño n x n.
        b (array_like): vector de terminos independientes de tamaño n.
        tol (float): tolerancia minima para detectar pivotes nulos.
    Salida:
        np.ndarray: vector solucion x de tamaño n.
    Complejidad:
        O(n^3) en tiempo y O(n^2) en memoria.
    """
    rhs = np.array(b, dtype=float, copy=False)
    P, L, U = lu_factorization(A, tol=tol)
    n = L.shape[0]
    if rhs.ndim != 1 or rhs.shape[0] != n:
        raise ValueError("El vector b debe tener la misma dimension que A.")

    pb = P @ rhs
    y = np.zeros(n, dtype=float)
    for i in range(n):
        y[i] = pb[i] - float(np.dot(L[i, :i], y[:i]))

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - float(np.dot(U[i, i + 1 :], x[i + 1 :]))) / U[i, i]
    return x


def thomas_tridiagonal(lower, diag, upper, rhs, tol=1e-12):
    """Resuelve un sistema tridiagonal mediante el algoritmo de Thomas.

    Entrada:
        lower (array_like): subdiagonal de longitud n - 1.
        diag (array_like): diagonal principal de longitud n.
        upper (array_like): superdiagonal de longitud n - 1.
        rhs (array_like): vector derecho de longitud n.
        tol (float): tolerancia minima para evitar division entre cero.
    Salida:
        np.ndarray: vector solucion de longitud n.
    Complejidad:
        O(n) en tiempo y O(n) en memoria.
    """
    a = np.array(lower, dtype=float, copy=True)
    b = np.array(diag, dtype=float, copy=True)
    c = np.array(upper, dtype=float, copy=True)
    d = np.array(rhs, dtype=float, copy=True)

    n = len(b)
    if n == 0:
        raise ValueError("El sistema tridiagonal no puede estar vacio.")
    if len(a) != max(0, n - 1) or len(c) != max(0, n - 1) or len(d) != n:
        raise ValueError("Dimensiones incompatibles en el sistema tridiagonal.")

    for i in range(1, n):
        if abs(b[i - 1]) <= tol:
            raise SingularMatrixError("Pivote nulo en el sistema tridiagonal.")
        w = a[i - 1] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]

    if abs(b[n - 1]) <= tol:
        raise SingularMatrixError("Pivote nulo en el sistema tridiagonal.")

    x = np.zeros(n, dtype=float)
    x[n - 1] = d[n - 1] / b[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def solve_least_squares(X, y, tol=1e-12):
    """Resuelve min ||X w - y||_2 mediante ecuaciones normales y pivoteo parcial.

    Entrada:
        X (array_like): matriz de diseño de tamaño m x n.
        y (array_like): vector objetivo de tamaño m.
        tol (float): tolerancia para detectar matriz normal singular.
    Salida:
        np.ndarray: vector de parametros w de tamaño n.
    Complejidad:
        O(m * n^2 + n^3) en tiempo y O(n^2) en memoria.
    """
    X_arr = np.array(X, dtype=float, copy=False)
    y_arr = np.array(y, dtype=float, copy=False)
    if X_arr.ndim != 2:
        raise ValueError("X debe ser una matriz bidimensional.")
    if y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Las dimensiones de X e y no coinciden.")
    if X_arr.shape[0] < X_arr.shape[1]:
        raise ValueError("Se requieren al menos tantas ecuaciones como incognitas.")

    A_norm = X_arr.T @ X_arr
    b_norm = X_arr.T @ y_arr
    return gaussian_elimination(A_norm, b_norm, tol=tol)


def residual_norm(A, x, b):
    """Calcula la norma euclidiana y norma infinito del residuo Ax - b.

    Entrada:
        A (array_like): matriz de tamaño m x n.
        x (array_like): vector solucion de tamaño n.
        b (array_like): vector independiente de tamaño m.
    Salida:
        tuple: (norma_l2, norma_linf) como flotantes.
    Complejidad:
        O(m * n) en tiempo y O(m) en memoria.
    """
    A_arr = np.array(A, dtype=float, copy=False)
    x_arr = np.array(x, dtype=float, copy=False)
    b_arr = np.array(b, dtype=float, copy=False)
    r = A_arr @ x_arr - b_arr
    l2 = float(np.sqrt(np.sum(r * r)))
    linf = float(np.max(np.abs(r))) if len(r) > 0 else 0.0
    return l2, linf
