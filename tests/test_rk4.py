import numpy as np
import pytest

from src.models.sir_model import simulate_sir
from src.numerics.rk4_solver import rk4_integrate


def test_rk4_fourth_order_convergence():
    # EDO dy/dt = -y + t, y(0) = 1 => y(t) = t - 1 + 2*exp(-t)
    f = lambda t, y: np.array([-y[0] + t], dtype=float)
    exact = lambda t: t - 1.0 + 2.0 * np.exp(-t)

    t_end = 2.0
    y0 = [1.0]
    errors = []
    for h in (0.4, 0.2, 0.1):
        t_vals, y_vals = rk4_integrate(f, 0.0, y0, t_end, h)
        assert abs(t_vals[-1] - t_end) < 1e-12
        errors.append(abs(y_vals[-1, 0] - exact(t_end)))

    ratio_1 = errors[0] / errors[1]
    ratio_2 = errors[1] / errors[2]
    # Para orden 4 al reducir h a la mitad el error disminuye ~ 2^4 = 16 veces
    assert ratio_1 > 12.0
    assert ratio_2 > 14.0


def test_sir_population_conservation():
    S0, I0, R0 = 990.0, 10.0, 0.0
    N = S0 + I0 + R0
    sim = simulate_sir(S0=S0, I0=I0, R0=R0, beta=0.45, gamma=0.12, T=60.0, h=0.25)

    totals = sim["S"] + sim["I"] + sim["R"]
    max_drift = np.max(np.abs(totals - N))
    assert max_drift < 1e-10
    assert np.all(sim["S"] >= 0.0)
    assert np.all(sim["I"] >= 0.0)
    assert np.all(sim["R"] >= 0.0)


def test_rk4_and_sir_invalid_inputs():
    with pytest.raises(ValueError):
        rk4_integrate(lambda t, y: y, 0.0, [1.0], 5.0, 0.0)
    with pytest.raises(ValueError):
        rk4_integrate(lambda t, y: y, 0.0, [1.0], 5.0, -0.1)
    with pytest.raises(ValueError):
        simulate_sir(S0=-10.0, I0=5.0, R0=0.0, beta=0.3, gamma=0.1, T=30.0, h=0.5)
    with pytest.raises(ValueError):
        simulate_sir(S0=100.0, I0=5.0, R0=0.0, beta=0.3, gamma=0.1, T=30.0, h=0.0)
