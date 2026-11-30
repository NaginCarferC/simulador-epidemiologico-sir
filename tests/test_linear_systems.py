import numpy as np
import pytest

from src.numerics.linear_systems import (
    SingularMatrixError,
    gaussian_elimination,
    lu_factorization,
    residual_norm,
    solve_least_squares,
    solve_lu,
    thomas_tridiagonal,
)


def test_gaussian_and_lu_residual_near_zero():
    A = np.array(
        [
            [2.0, 1.0, -1.0, 3.0],
            [-3.0, -1.0, 2.0, -1.0],
            [-2.0, 1.0, 2.0, 2.0],
            [1.0, 2.0, -1.0, 4.0],
        ]
    )
    x_exact = np.array([1.0, -2.0, 3.0, 0.5])
    b = A @ x_exact

    x_gauss = gaussian_elimination(A, b)
    x_lu = solve_lu(A, b)

    l2_g, linf_g = residual_norm(A, x_gauss, b)
    l2_lu, linf_lu = residual_norm(A, x_lu, b)

    assert l2_g < 1e-12
    assert linf_g < 1e-12
    assert l2_lu < 1e-12
    assert linf_lu < 1e-12
    assert np.max(np.abs(x_gauss - x_exact)) < 1e-12
    assert np.max(np.abs(x_lu - x_exact)) < 1e-12

    P, L, U = lu_factorization(A)
    assert np.max(np.abs(P @ A - L @ U)) < 1e-12


def test_ill_conditioned_hilbert_matrix():
    n = 6
    H = np.array([[1.0 / (i + j + 1.0) for j in range(n)] for i in range(n)])
    x_exact = np.ones(n, dtype=float)
    b = H @ x_exact

    x_gauss = gaussian_elimination(H, b)
    x_lu = solve_lu(H, b)

    l2_g, _ = residual_norm(H, x_gauss, b)
    l2_lu, _ = residual_norm(H, x_lu, b)

    # En matriz de Hilbert 6x6 (cond ~ 1.5e7) el residuo sigue siendo muy pequeño
    assert l2_g < 1e-10
    assert l2_lu < 1e-10
    # Con doble precision y pivoteo parcial la solucion mantiene alta exactitud
    assert np.max(np.abs(x_gauss - x_exact)) < 1e-6


def test_singular_matrix_raises_error():
    A_sing = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [1.0, 1.0, 1.0],
        ]
    )
    b = np.array([1.0, 2.0, 3.0])

    with pytest.raises(SingularMatrixError):
        gaussian_elimination(A_sing, b)
    with pytest.raises(SingularMatrixError):
        solve_lu(A_sing, b)


def test_thomas_and_least_squares():
    lower = np.array([1.0, 1.0, 1.0])
    diag = np.array([4.0, 4.0, 4.0, 4.0])
    upper = np.array([1.0, 1.0, 1.0])
    rhs = np.array([5.0, 6.0, 6.0, 5.0])

    x_thomas = thomas_tridiagonal(lower, diag, upper, rhs)
    assert np.max(np.abs(x_thomas - np.ones(4))) < 1e-12

    X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
    y = np.array([3.0, 5.0, 7.0, 9.0])
    w = solve_least_squares(X, y)
    assert np.max(np.abs(w - np.array([1.0, 2.0]))) < 1e-12
