import csv
import numpy as np

from src.numerics.interpolation import reconstruct_series
from src.numerics.linear_systems import SingularMatrixError, residual_norm, solve_least_squares
from src.numerics.rk4_solver import rk4_integrate


class CSVFormatError(ValueError):
    """Error lanzado cuando un archivo CSV tiene formato invalido o corrupto."""


def validate_sir_inputs(S0, I0, R0, T, h):
    """Valida condiciones iniciales y parametros de integracion del modelo SIR.

    Entrada:
        S0 (float): poblacion susceptible inicial.
        I0 (float): poblacion infectada inicial.
        R0 (float): poblacion recuperada inicial.
        T (float): horizonte de simulacion en dias.
        h (float): tamaño de paso de integracion.
    Salida:
        tuple: (S0, I0, R0, T, h) validados como flotantes.
    Complejidad:
        O(1).
    """
    try:
        s_val = float(S0)
        i_val = float(I0)
        r_val = float(R0)
        t_val = float(T)
        h_val = float(h)
    except (TypeError, ValueError) as exc:
        raise ValueError("Todos los parametros numericos deben ser numeros validos.") from exc

    if any(np.isnan(v) or np.isinf(v) for v in (s_val, i_val, r_val, t_val, h_val)):
        raise ValueError("Los parametros no pueden ser NaN ni infinito.")
    if s_val < 0 or i_val < 0 or r_val < 0:
        raise ValueError("Las poblaciones iniciales no pueden ser negativas.")
    if s_val + i_val + r_val <= 0:
        raise ValueError("La poblacion total debe ser mayor que cero.")
    if t_val <= 0:
        raise ValueError("El tiempo total T debe ser mayor que cero.")
    if h_val <= 0:
        raise ValueError("El tamaño de paso h debe ser mayor que cero.")

    return s_val, i_val, r_val, t_val, h_val


def _parse_optional_float(cell_text, row_idx, col_name):
    text = cell_text.strip()
    if text == "" or text.lower() in {"na", "nan", "null", "none"}:
        return np.nan
    try:
        val = float(text)
    except ValueError as exc:
        raise CSVFormatError(
            f"Valor no numerico en la fila {row_idx}, columna {col_name}: {text}"
        ) from exc
    if val < 0:
        raise CSVFormatError(
            f"Valor negativo no permitido en la fila {row_idx}, columna {col_name}: {val}"
        )
    return val


def load_epidemic_csv(filepath):
    """Carga un archivo CSV epidemiologico y alinea los datos en una malla diaria.

    Entrada:
        filepath (str): ruta del archivo CSV con columnas t/dia, S, I, R.
    Salida:
        dict: contiene t_grid, S_raw, I_raw, R_raw, N y cantidad de huecos.
    Complejidad:
        O(m) donde m es el numero de filas o dias del rango temporal.
    """
    try:
        with open(filepath, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            rows = list(reader)
    except OSError as exc:
        raise CSVFormatError(f"No se pudo leer el archivo CSV: {exc}") from exc

    if len(rows) < 3:
        raise CSVFormatError("El archivo CSV debe tener encabezado y al menos dos filas de datos.")

    headers = [h.strip().lower() for h in rows[0]]
    col_map = {}
    aliases = {
        "t": {"t", "dia", "dias", "day", "days", "tiempo"},
        "S": {"s", "susceptibles", "susceptible"},
        "I": {"i", "infectados", "infected", "activos"},
        "R": {"r", "recuperados", "recovered"},
    }
    for key, valid_names in aliases.items():
        for idx, name in enumerate(headers):
            if name in valid_names:
                col_map[key] = idx
                break

    missing_cols = [k for k in ("t", "S", "I", "R") if k not in col_map]
    if missing_cols:
        raise CSVFormatError(
            f"Faltan columnas requeridas en el CSV: {', '.join(missing_cols)}. "
            "Se esperan t/dia, S, I, R."
        )

    parsed_rows = []
    for row_idx, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) <= max(col_map.values()):
            raise CSVFormatError(f"Fila {row_idx} incompleta: faltan columnas.")
        try:
            t_val = float(row[col_map["t"]].strip())
        except ValueError as exc:
            raise CSVFormatError(f"Tiempo invalido en la fila {row_idx}.") from exc
        if t_val < 0 or np.isnan(t_val):
            raise CSVFormatError(f"El tiempo debe ser no negativo en la fila {row_idx}.")

        s_val = _parse_optional_float(row[col_map["S"]], row_idx, "S")
        i_val = _parse_optional_float(row[col_map["I"]], row_idx, "I")
        r_val = _parse_optional_float(row[col_map["R"]], row_idx, "R")
        parsed_rows.append((t_val, s_val, i_val, r_val))

    if len(parsed_rows) < 2:
        raise CSVFormatError("El CSV debe contener al menos dos filas validas.")

    parsed_rows.sort(key=lambda item: item[0])
    times = [item[0] for item in parsed_rows]
    for idx in range(1, len(times)):
        if times[idx] <= times[idx - 1]:
            raise CSVFormatError("Los tiempos en el CSV deben ser estrictamente crecientes.")

    # Si los tiempos son enteros, construimos una malla diaria completa para detectar dias faltantes
    is_integer_days = all(abs(t - round(t)) < 1e-9 for t in times)
    if is_integer_days:
        t_min = int(round(times[0]))
        t_max = int(round(times[-1]))
        t_grid = np.arange(t_min, t_max + 1, dtype=float)
        n_grid = len(t_grid)
        S_raw = np.full(n_grid, np.nan, dtype=float)
        I_raw = np.full(n_grid, np.nan, dtype=float)
        R_raw = np.full(n_grid, np.nan, dtype=float)
        for t_val, s_val, i_val, r_val in parsed_rows:
            pos = int(round(t_val)) - t_min
            S_raw[pos] = s_val
            I_raw[pos] = i_val
            R_raw[pos] = r_val
    else:
        t_grid = np.array(times, dtype=float)
        S_raw = np.array([item[1] for item in parsed_rows], dtype=float)
        I_raw = np.array([item[2] for item in parsed_rows], dtype=float)
        R_raw = np.array([item[3] for item in parsed_rows], dtype=float)

    complete_mask = (~np.isnan(S_raw)) & (~np.isnan(I_raw)) & (~np.isnan(R_raw))
    if np.any(complete_mask):
        totals = S_raw[complete_mask] + I_raw[complete_mask] + R_raw[complete_mask]
        N_est = float(np.median(totals))
    else:
        raise CSVFormatError("El CSV necesita al menos una fila completa con S, I y R.")

    if N_est <= 0:
        raise CSVFormatError("La poblacion total en el CSV debe ser mayor que cero.")

    return {
        "t_grid": t_grid,
        "S_raw": S_raw,
        "I_raw": I_raw,
        "R_raw": R_raw,
        "N": N_est,
    }


def interpolate_epidemic_data(t_grid, S_raw, I_raw, R_raw, method="spline"):
    """Reconstruye los huecos de S, I y R mediante interpolacion numerica.

    Entrada:
        t_grid (np.ndarray): tiempos de la serie.
        S_raw, I_raw, R_raw (np.ndarray): series con posibles valores NaN.
        method (str): spline o newton.
    Salida:
        dict: series reconstruidas S, I, R y mascaras de puntos interpolados.
    Complejidad:
        O(n) con spline cubico o O(n * degree^2) con Newton por tramos.
    """
    S_rec, S_mask = reconstruct_series(t_grid, S_raw, method=method)
    I_rec, I_mask = reconstruct_series(t_grid, I_raw, method=method)
    R_rec, R_mask = reconstruct_series(t_grid, R_raw, method=method)

    S_rec = np.clip(S_rec, 0.0, None)
    I_rec = np.clip(I_rec, 0.0, None)
    R_rec = np.clip(R_rec, 0.0, None)

    any_interpolated = S_mask | I_mask | R_mask
    return {
        "t": np.array(t_grid, dtype=float, copy=True),
        "S": S_rec,
        "I": I_rec,
        "R": R_rec,
        "interpolated_mask": any_interpolated,
        "missing_count": int(np.sum(any_interpolated)),
    }


def calibrate_sir_parameters(t, S, I, R):
    """Estima beta y gamma del modelo SIR por minimos cuadrados lineales.

    Entrada:
        t (np.ndarray): vector de tiempos creciente de longitud n >= 3.
        S, I, R (np.ndarray): series temporales completas de los compartimentos.
    Salida:
        dict: beta, gamma, r0 y residuo L2 del sistema normal.
    Complejidad:
        O(n) para construir el sistema y O(1) para resolver el sistema 2x2.
    """
    t_arr = np.asarray(t, dtype=float)
    S_arr = np.asarray(S, dtype=float)
    I_arr = np.asarray(I, dtype=float)
    R_arr = np.asarray(R, dtype=float)

    n = len(t_arr)
    if n < 3:
        raise ValueError("Se necesitan al menos 3 puntos temporales para calibrar parametros.")

    N_arr = S_arr + I_arr + R_arr
    N_mean = float(np.mean(N_arr))
    if N_mean <= 0:
        raise ValueError("La poblacion total debe ser positiva para calibrar.")

    # Derivadas temporales con diferencias finitas centradas en nodos interiores
    dS = np.empty(n - 2, dtype=float)
    dI = np.empty(n - 2, dtype=float)
    dR = np.empty(n - 2, dtype=float)

    for k in range(1, n - 1):
        dt = t_arr[k + 1] - t_arr[k - 1]
        if dt <= 0:
            raise ValueError("Los tiempos deben ser estrictamente crecientes.")
        dS[k - 1] = (S_arr[k + 1] - S_arr[k - 1]) / dt
        dI[k - 1] = (I_arr[k + 1] - I_arr[k - 1]) / dt
        dR[k - 1] = (R_arr[k + 1] - R_arr[k - 1]) / dt

    S_mid = S_arr[1:-1]
    I_mid = I_arr[1:-1]
    contact = (S_mid * I_mid) / N_mean

    m_inner = n - 2
    X = np.zeros((3 * m_inner, 2), dtype=float)
    y = np.zeros(3 * m_inner, dtype=float)

    # Ecuacion dS/dt = -beta * (S*I/N)
    X[0:m_inner, 0] = -contact
    y[0:m_inner] = dS

    # Ecuacion dI/dt = beta * (S*I/N) - gamma * I
    X[m_inner : 2 * m_inner, 0] = contact
    X[m_inner : 2 * m_inner, 1] = -I_mid
    y[m_inner : 2 * m_inner] = dI

    # Ecuacion dR/dt = gamma * I
    X[2 * m_inner : 3 * m_inner, 1] = I_mid
    y[2 * m_inner : 3 * m_inner] = dR

    try:
        params = solve_least_squares(X, y)
    except SingularMatrixError as exc:
        raise SingularMatrixError(
            "No se pudieron calibrar beta y gamma porque la matriz de datos es singular."
        ) from exc

    beta = float(params[0])
    gamma = float(params[1])

    if beta < 0 or gamma <= 0:
        raise ValueError(
            f"Calibracion inconsistente (beta={beta:.4f}, gamma={gamma:.4f}). "
            "Verifique que los datos representen un brote SIR valido."
        )

    A_norm = X.T @ X
    b_norm = X.T @ y
    l2_res, linf_res = residual_norm(A_norm, params, b_norm)

    return {
        "beta": beta,
        "gamma": gamma,
        "r0": beta / gamma,
        "normal_residual_l2": l2_res,
        "normal_residual_linf": linf_res,
    }


def simulate_sir(
    S0,
    I0,
    R0,
    beta,
    gamma,
    T,
    h,
    t0=0.0,
    intervention_day=None,
    intervention_factor=1.0,
    vaccination_rate=0.0,
):
    """Simula el modelo SIR con RK4 y soporte para intervenciones sanitarias.

    Entrada:
        S0, I0, R0 (float): condiciones iniciales.
        beta (float): tasa de transmision base.
        gamma (float): tasa de recuperacion.
        T (float): duracion total de la simulacion.
        h (float): tamaño de paso para RK4.
        t0 (float): tiempo inicial.
        intervention_day (float or None): dia en que inicia la reduccion de contacto.
        intervention_factor (float): multiplicador sobre beta tras intervention_day.
        vaccination_rate (float): fraccion diaria de susceptibles vacunados.
    Salida:
        dict: arreglos t, S, I, R y poblacion total N.
    Complejidad:
        O(T / h) evaluaciones de RK4.
    """
    s_val, i_val, r_val, t_val, h_val = validate_sir_inputs(S0, I0, R0, T, h)
    if beta < 0 or gamma < 0:
        raise ValueError("Las tasas beta y gamma no pueden ser negativas.")
    if intervention_factor < 0:
        raise ValueError("El factor de intervencion no puede ser negativo.")
    if vaccination_rate < 0:
        raise ValueError("La tasa de vacunacion no puede ser negativa.")

    N_total = s_val + i_val + r_val

    def sir_ode(t_curr, state):
        s_curr, i_curr, _ = state
        beta_eff = beta
        if intervention_day is not None and t_curr >= intervention_day:
            beta_eff = beta * intervention_factor
        vacc_eff = 0.0
        if intervention_day is None or t_curr >= intervention_day:
            vacc_eff = vaccination_rate

        infection_flow = (beta_eff * s_curr * i_curr) / N_total
        recovery_flow = gamma * i_curr
        vacc_flow = vacc_eff * s_curr

        ds_dt = -infection_flow - vacc_flow
        di_dt = infection_flow - recovery_flow
        dr_dt = recovery_flow + vacc_flow
        return np.array([ds_dt, di_dt, dr_dt], dtype=float)

    t_sim, states = rk4_integrate(sir_ode, t0, [s_val, i_val, r_val], t0 + t_val, h_val)
    return {
        "t": t_sim,
        "S": states[:, 0],
        "I": states[:, 1],
        "R": states[:, 2],
        "N": N_total,
    }


def _linear_eval_on_grid(t_sim, y_sim, t_targets):
    """Evalua una curva simulada sobre instantes objetivo usando interpolacion lineal local."""
    out = np.empty(len(t_targets), dtype=float)
    for idx, t_val in enumerate(t_targets):
        if t_val <= t_sim[0]:
            out[idx] = y_sim[0]
        elif t_val >= t_sim[-1]:
            out[idx] = y_sim[-1]
        else:
            pos = int(np.searchsorted(t_sim, t_val))
            if abs(t_sim[pos] - t_val) < 1e-12:
                out[idx] = y_sim[pos]
            else:
                t0, t1 = t_sim[pos - 1], t_sim[pos]
                w = (t_val - t0) / (t1 - t0)
                out[idx] = (1.0 - w) * y_sim[pos - 1] + w * y_sim[pos]
    return out


def compute_indicators(sim_result, beta, gamma, t_obs=None, I_obs=None):
    """Calcula indicadores epidemiologicos y RMSE frente a datos observados.

    Entrada:
        sim_result (dict): salida de simulate_sir.
        beta (float): tasa de transmision calibrada o configurada.
        gamma (float): tasa de recuperacion calibrada o configurada.
        t_obs (np.ndarray or None): tiempos de referencia observados.
        I_obs (np.ndarray or None): infectados de referencia observados.
    Salida:
        dict: pico de infectados, dia del pico, camas estimadas, R0 y RMSE.
    Complejidad:
        O(m) donde m es la longitud de los arreglos simulados.
    """
    t_sim = sim_result["t"]
    I_sim = sim_result["I"]
    R_sim = sim_result["R"]

    peak_idx = int(np.argmax(I_sim))
    peak_infected = float(I_sim[peak_idx])
    peak_day = float(t_sim[peak_idx])
    hospital_beds = 0.05 * peak_infected
    r0 = beta / gamma if gamma > 0 else float("inf")

    rmse = None
    if t_obs is not None and I_obs is not None and len(t_obs) > 0:
        valid = ~np.isnan(I_obs)
        if np.any(valid):
            t_v = np.asarray(t_obs, dtype=float)[valid]
            i_v = np.asarray(I_obs, dtype=float)[valid]
            in_range = (t_v >= t_sim[0]) & (t_v <= t_sim[-1])
            if np.any(in_range):
                pred = _linear_eval_on_grid(t_sim, I_sim, t_v[in_range])
                diff = pred - i_v[in_range]
                rmse = float(np.sqrt(np.mean(diff * diff)))

    return {
        "peak_infected": peak_infected,
        "peak_day": peak_day,
        "hospital_beds_5pct": hospital_beds,
        "final_recovered": float(R_sim[-1]),
        "r0": float(r0),
        "rmse_infected": rmse,
    }


def run_pipeline_from_data(
    dataset,
    T=None,
    h=0.5,
    method="spline",
    intervention_day=None,
    intervention_factor=1.0,
    vaccination_rate=0.0,
):
    """Ejecuta el pipeline completo: interpolacion -> calibracion -> RK4.

    Entrada:
        dataset (dict): diccionario devuelto por load_epidemic_csv.
        T (float or None): horizonte temporal; si es None usa la duracion del dataset.
        h (float): tamaño de paso para RK4.
        method (str): metodo de interpolacion, spline o newton.
        intervention_day (float or None): dia de inicio de intervencion.
        intervention_factor (float): factor multiplicativo sobre beta.
        vaccination_rate (float): tasa diaria de vacunacion.
    Salida:
        dict: resultados de reconstruccion, calibracion, simulacion e indicadores.
    Complejidad:
        O(n + T / h).
    """
    rec = interpolate_epidemic_data(
        dataset["t_grid"],
        dataset["S_raw"],
        dataset["I_raw"],
        dataset["R_raw"],
        method=method,
    )
    calib = calibrate_sir_parameters(rec["t"], rec["S"], rec["I"], rec["R"])

    t0 = float(rec["t"][0])
    horizon = float(rec["t"][-1] - t0) if T is None else float(T)
    sim = simulate_sir(
        S0=rec["S"][0],
        I0=rec["I"][0],
        R0=rec["R"][0],
        beta=calib["beta"],
        gamma=calib["gamma"],
        T=horizon,
        h=h,
        t0=t0,
        intervention_day=intervention_day,
        intervention_factor=intervention_factor,
        vaccination_rate=vaccination_rate,
    )
    indicators = compute_indicators(
        sim,
        calib["beta"],
        calib["gamma"],
        t_obs=dataset["t_grid"],
        I_obs=dataset["I_raw"],
    )
    return {
        "reconstructed": rec,
        "calibration": calib,
        "simulation": sim,
        "indicators": indicators,
    }
