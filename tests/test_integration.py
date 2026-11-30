import csv
import numpy as np
import pytest

from src.models.sir_model import (
    CSVFormatError,
    compute_indicators,
    load_epidemic_csv,
    run_pipeline_from_data,
    simulate_sir,
)


def test_end_to_end_pipeline_with_20_percent_missing_csv(tmp_path):
    # Generamos un brote sintetico exacto de 40 dias y eliminamos el 20% de las filas/celdas
    beta_true = 0.42
    gamma_true = 0.14
    sim_true = simulate_sir(
        S0=980.0,
        I0=20.0,
        R0=0.0,
        beta=beta_true,
        gamma=gamma_true,
        T=40.0,
        h=1.0,
    )

    csv_path = tmp_path / "brote_20_huecos.csv"
    missing_days = {4, 5, 11, 12, 18, 22, 27, 33}  # 8 de 41 dias ~ 20%
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dia", "S", "I", "R"])
        for idx, day in enumerate(sim_true["t"]):
            day_int = int(round(day))
            if day_int in missing_days:
                # Alternamos filas omitidas y celdas vacias para probar ambos casos
                if day_int % 2 == 0:
                    continue
                writer.writerow([day_int, "", "", ""])
            else:
                writer.writerow(
                    [
                        day_int,
                        f"{sim_true['S'][idx]:.4f}",
                        f"{sim_true['I'][idx]:.4f}",
                        f"{sim_true['R'][idx]:.4f}",
                    ]
                )

    dataset = load_epidemic_csv(str(csv_path))
    result = run_pipeline_from_data(dataset, h=0.5, method="spline")

    beta_est = result["calibration"]["beta"]
    gamma_est = result["calibration"]["gamma"]
    rmse = result["indicators"]["rmse_infected"]

    assert result["reconstructed"]["missing_count"] == len(missing_days)
    assert abs(beta_est - beta_true) / beta_true < 0.05
    assert abs(gamma_est - gamma_true) / gamma_true < 0.05
    assert rmse is not None and rmse < 10.0


def test_intervention_reduces_peak():
    sim_base = simulate_sir(
        S0=990.0, I0=10.0, R0=0.0, beta=0.45, gamma=0.12, T=60.0, h=0.5
    )
    sim_quarantine = simulate_sir(
        S0=990.0,
        I0=10.0,
        R0=0.0,
        beta=0.45,
        gamma=0.12,
        T=60.0,
        h=0.5,
        intervention_day=15.0,
        intervention_factor=0.5,
    )
    ind_base = compute_indicators(sim_base, 0.45, 0.12)
    ind_quar = compute_indicators(sim_quarantine, 0.45, 0.12)
    assert ind_quar["peak_infected"] < ind_base["peak_infected"]


def test_malformed_csv_errors(tmp_path):
    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text("fecha,casos\n1,10\n2,20\n", encoding="utf-8")
    with pytest.raises(CSVFormatError):
        load_epidemic_csv(str(bad_header))

    bad_value = tmp_path / "bad_value.csv"
    bad_value.write_text("dia,S,I,R\n0,990,10,0\n1,abc,15,1\n2,970,25,5\n", encoding="utf-8")
    with pytest.raises(CSVFormatError):
        load_epidemic_csv(str(bad_value))

    negative_pop = tmp_path / "negative.csv"
    negative_pop.write_text("dia,S,I,R\n0,990,10,0\n1,980,-5,5\n2,970,20,10\n", encoding="utf-8")
    with pytest.raises(CSVFormatError):
        load_epidemic_csv(str(negative_pop))
