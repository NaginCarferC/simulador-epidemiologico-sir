import tkinter as tk
from unittest.mock import patch
import pytest

from src.ui.app import EpidemicSimulatorApp


def _make_headless_app():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No hay servidor grafico disponible para Tkinter.")
    root.withdraw()
    app = EpidemicSimulatorApp(root)
    return root, app


def test_ui_rejects_non_positive_step():
    root, app = _make_headless_app()
    try:
        app.var_h.set("0")
        with patch("tkinter.messagebox.showerror") as mock_err:
            app.run_manual_simulation(show_errors=True)
            assert mock_err.called

        app.var_h.set("-0.5")
        with patch("tkinter.messagebox.showerror") as mock_err:
            app.run_manual_simulation(show_errors=True)
            assert mock_err.called
    finally:
        root.destroy()


def test_ui_rejects_negative_population():
    root, app = _make_headless_app()
    try:
        app.var_s0.set("-100")
        with patch("tkinter.messagebox.showerror") as mock_err:
            app.run_manual_simulation(show_errors=True)
            assert mock_err.called
    finally:
        root.destroy()


def test_ui_rejects_malformed_csv(tmp_path):
    bad_csv = tmp_path / "malo.csv"
    bad_csv.write_text("col1,col2\n1,2\n3,4\n", encoding="utf-8")

    root, app = _make_headless_app()
    try:
        with patch("tkinter.filedialog.askopenfilename", return_value=str(bad_csv)):
            with patch("tkinter.messagebox.showerror") as mock_err:
                app.on_load_csv()
                assert mock_err.called
    finally:
        root.destroy()


def test_ui_rejects_singular_calibration_csv(tmp_path):
    # Serie constante sin contagios produce matriz de diseno singular
    const_csv = tmp_path / "constante.csv"
    const_csv.write_text(
        "dia,S,I,R\n0,1000,0,0\n1,1000,0,0\n2,1000,0,0\n3,1000,0,0\n",
        encoding="utf-8",
    )

    root, app = _make_headless_app()
    try:
        with patch("tkinter.filedialog.askopenfilename", return_value=str(const_csv)):
            with patch("tkinter.messagebox.showerror") as mock_err:
                app.on_load_csv()
                assert mock_err.called
    finally:
        root.destroy()
