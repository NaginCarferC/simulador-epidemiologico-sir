import numpy as np
import pytest

from src.numerics.interpolation import (
    lagrange_interpolate,
    natural_cubic_spline,
    newton_divided_differences,
    evaluate_newton_polynomial,
    piecewise_newton_interpolate,
    reconstruct_series,
)


def test_spline_against_known_analytical_function():
    x_nodes = np.linspace(0.0, np.pi, 17)
    y_nodes = np.sin(x_nodes) + 2.0

    x_eval = np.linspace(0.05, np.pi - 0.05, 40)
    y_true = np.sin(x_eval) + 2.0
    y_interp = natural_cubic_spline(x_nodes, y_nodes, x_eval)

    abs_err = np.max(np.abs(y_interp - y_true))
    rel_err = np.max(np.abs(y_interp - y_true) / np.abs(y_true))

    assert abs_err < 1e-4
    assert rel_err < 5e-5

    # Con segunda derivada no nula en los bordes, el error acotado sigue siendo pequeno
    y_nodes_mix = np.sin(x_nodes) + 0.25 * np.cos(2.0 * x_nodes) + 2.0
    y_true_mix = np.sin(x_eval) + 0.25 * np.cos(2.0 * x_eval) + 2.0
    y_interp_mix = natural_cubic_spline(x_nodes, y_nodes_mix, x_eval)
    assert np.max(np.abs(y_interp_mix - y_true_mix)) < 3e-3
    assert np.max(np.abs(y_interp_mix - y_true_mix) / np.abs(y_true_mix)) < 2e-3


def test_newton_and_lagrange_exact_for_cubic_polynomial():
    poly = lambda t: 2.0 * t**3 - 3.0 * t**2 + 0.5 * t + 4.0
    x_nodes = np.array([0.0, 1.0, 2.0, 3.5])
    y_nodes = poly(x_nodes)
    x_eval = np.array([0.5, 1.5, 2.75])
    y_true = poly(x_eval)

    coef = newton_divided_differences(x_nodes, y_nodes)
    y_newton = evaluate_newton_polynomial(x_nodes, coef, x_eval)
    y_lagrange = lagrange_interpolate(x_nodes, y_nodes, x_eval)

    assert np.max(np.abs(y_newton - y_true)) < 1e-12
    assert np.max(np.abs(y_lagrange - y_true)) < 1e-12


def test_piecewise_newton_and_reconstruct_series():
    t = np.arange(0.0, 21.0, 1.0)
    y_true = 100.0 * np.exp(-0.05 * (t - 10.0) ** 2) + 10.0
    y_gapped = y_true.copy()
    gap_indices = [3, 4, 9, 14, 15]
    y_gapped[gap_indices] = np.nan

    y_rec_spline, mask_spline = reconstruct_series(t, y_gapped, method="spline")
    y_rec_newton, mask_newton = reconstruct_series(t, y_gapped, method="newton")

    assert np.array_equal(mask_spline, np.isnan(y_gapped))
    assert np.array_equal(mask_newton, np.isnan(y_gapped))
    assert not np.any(np.isnan(y_rec_spline))
    assert not np.any(np.isnan(y_rec_newton))

    rel_err_spline = np.max(np.abs(y_rec_spline - y_true) / y_true)
    rel_err_newton = np.max(np.abs(y_rec_newton - y_true) / y_true)
    assert rel_err_spline < 0.03
    assert rel_err_newton < 0.05


def test_interpolation_invalid_inputs():
    with pytest.raises(ValueError):
        natural_cubic_spline([1.0, 1.0, 2.0], [1.0, 2.0, 3.0], [1.5])
    with pytest.raises(ValueError):
        piecewise_newton_interpolate([0.0], [1.0], [0.5])
