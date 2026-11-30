import csv
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from src.models.sir_model import (
    CSVFormatError,
    calibrate_sir_parameters,
    compute_indicators,
    interpolate_epidemic_data,
    load_epidemic_csv,
    simulate_sir,
    validate_sir_inputs,
)
from src.numerics.linear_systems import SingularMatrixError


class EpidemicSimulatorApp:
    """Interfaz grafica principal en Tkinter para el simulador epidemiologico SIR."""

    def __init__(self, root):
        self.root = root
        self.root.title("Simulador Epidemiologico SIR - Metodos Numericos UNSA")
        self.root.geometry("1260x780")
        self.root.minsize(1060, 680)

        self.dataset = None
        self.reconstructed = None
        self.calibration = None
        self.sim_base = None
        self.sim_current = None
        self.indicators = None
        self._suppress_slider_callback = False

        self._build_variables()
        self._build_layout()
        self.run_manual_simulation(show_errors=False)

    def _build_variables(self):
        self.var_csv_path = tk.StringVar(value="Sin archivo cargado (modo manual)")
        self.var_interp_method = tk.StringVar(value="spline")
        self.var_s0 = tk.StringVar(value="990")
        self.var_i0 = tk.StringVar(value="10")
        self.var_r0 = tk.StringVar(value="0")
        self.var_T = tk.StringVar(value="60")
        self.var_h = tk.StringVar(value="0.5")
        self.var_beta = tk.StringVar(value="0.4200")
        self.var_gamma = tk.StringVar(value="0.1400")

        self.var_int_day = tk.DoubleVar(value=15.0)
        self.var_contact_red = tk.DoubleVar(value=0.0)
        self.var_vacc_rate = tk.DoubleVar(value=0.0)

        self.var_kpi_peak = tk.StringVar(value="-")
        self.var_kpi_day = tk.StringVar(value="-")
        self.var_kpi_beds = tk.StringVar(value="-")
        self.var_kpi_r0 = tk.StringVar(value="-")
        self.var_kpi_rmse = tk.StringVar(value="-")
        self.var_kpi_gaps = tk.StringVar(value="0")

    def _build_layout(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_panel = ttk.Frame(main_frame, width=340)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)

        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self._build_input_panel(left_panel)
        self._build_scenario_panel(left_panel)
        self._build_export_panel(left_panel)
        self._build_kpi_bar(right_panel)
        self._build_plot_panel(right_panel)

    def _build_input_panel(self, parent):
        box = ttk.LabelFrame(parent, text="1. Datos y condiciones iniciales", padding=10)
        box.pack(fill=tk.X, pady=(0, 8))

        btn_load = ttk.Button(box, text="Cargar archivo CSV...", command=self.on_load_csv)
        btn_load.pack(fill=tk.X, pady=(0, 4))

        lbl_file = ttk.Label(box, textvariable=self.var_csv_path, wraplength=300, foreground="#334155")
        lbl_file.pack(fill=tk.X, pady=(0, 6))

        method_frame = ttk.Frame(box)
        method_frame.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(method_frame, text="Interpolacion:").pack(side=tk.LEFT)
        combo = ttk.Combobox(
            method_frame,
            textvariable=self.var_interp_method,
            values=["spline", "newton"],
            state="readonly",
            width=12,
        )
        combo.pack(side=tk.RIGHT)

        grid = ttk.Frame(box)
        grid.pack(fill=tk.X)

        fields = [
            ("Susceptibles S0:", self.var_s0),
            ("Infectados I0:", self.var_i0),
            ("Recuperados R0:", self.var_r0),
            ("Tiempo T (dias):", self.var_T),
            ("Paso h (dias):", self.var_h),
            ("Tasa beta:", self.var_beta),
            ("Tasa gamma:", self.var_gamma),
        ]
        for row_idx, (label_text, var) in enumerate(fields):
            ttk.Label(grid, text=label_text).grid(row=row_idx, column=0, sticky=tk.W, pady=2)
            entry = ttk.Entry(grid, textvariable=var, width=14)
            entry.grid(row=row_idx, column=1, sticky=tk.E, pady=2)
        grid.columnconfigure(0, weight=1)

        btn_frame = ttk.Frame(box)
        btn_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(
            btn_frame,
            text="Calibrar y simular CSV",
            command=self.on_calibrate_and_simulate_csv,
        ).pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            btn_frame,
            text="Simular manual con RK4",
            command=lambda: self.run_manual_simulation(show_errors=True),
        ).pack(fill=tk.X)

    def _build_scenario_panel(self, parent):
        box = ttk.LabelFrame(parent, text="2. Escenarios de intervencion", padding=10)
        box.pack(fill=tk.X, pady=(0, 8))

        self.lbl_int_day = ttk.Label(box, text="Dia de inicio: 15")
        self.lbl_int_day.pack(anchor=tk.W)
        self.scale_int_day = ttk.Scale(
            box,
            from_=0,
            to=60,
            variable=self.var_int_day,
            command=self._on_slider_change,
        )
        self.scale_int_day.pack(fill=tk.X, pady=(0, 6))

        self.lbl_contact_red = ttk.Label(box, text="Reduccion de contagio (cuarentena): 0 %")
        self.lbl_contact_red.pack(anchor=tk.W)
        self.scale_contact = ttk.Scale(
            box,
            from_=0,
            to=80,
            variable=self.var_contact_red,
            command=self._on_slider_change,
        )
        self.scale_contact.pack(fill=tk.X, pady=(0, 6))

        self.lbl_vacc = ttk.Label(box, text="Vacunacion diaria: 0.0 %")
        self.lbl_vacc.pack(anchor=tk.W)
        self.scale_vacc = ttk.Scale(
            box,
            from_=0.0,
            to=3.0,
            variable=self.var_vacc_rate,
            command=self._on_slider_change,
        )
        self.scale_vacc.pack(fill=tk.X, pady=(0, 6))

        ttk.Button(box, text="Reiniciar intervenciones", command=self.on_reset_sliders).pack(fill=tk.X)

    def _build_export_panel(self, parent):
        box = ttk.LabelFrame(parent, text="3. Exportar resultados", padding=10)
        box.pack(fill=tk.X)

        ttk.Button(box, text="Exportar tabla RK4 (CSV)", command=self.on_export_csv).pack(
            fill=tk.X, pady=(0, 4)
        )
        ttk.Button(box, text="Exportar graficas (PNG)", command=self.on_export_png).pack(fill=tk.X)

    def _build_kpi_bar(self, parent):
        kpi_frame = ttk.LabelFrame(parent, text="Indicadores clave del brote", padding=8)
        kpi_frame.pack(fill=tk.X, pady=(0, 8))

        items = [
            ("Pico infectados", self.var_kpi_peak),
            ("Dia del pico", self.var_kpi_day),
            ("Camas est. (5%)", self.var_kpi_beds),
            ("Numero R0", self.var_kpi_r0),
            ("RMSE (infectados)", self.var_kpi_rmse),
            ("Huecos rellenados", self.var_kpi_gaps),
        ]
        for idx, (title, var) in enumerate(items):
            cell = ttk.Frame(kpi_frame, padding=(6, 2))
            cell.grid(row=0, column=idx, sticky=tk.EW)
            ttk.Label(cell, text=title, font=("Segoe UI", 8)).pack()
            ttk.Label(cell, textvariable=var, font=("Segoe UI", 11, "bold"), foreground="#0f172a").pack()
            kpi_frame.columnconfigure(idx, weight=1)

    def _build_plot_panel(self, parent):
        plot_box = ttk.LabelFrame(parent, text="Visualizacion de datos y simulacion RK4", padding=6)
        plot_box.pack(fill=tk.BOTH, expand=True)

        self.figure = Figure(figsize=(8.5, 5.8), dpi=100)
        self.ax_sir = self.figure.add_subplot(2, 1, 1)
        self.ax_inf = self.figure.add_subplot(2, 1, 2)
        self.figure.subplots_adjust(hspace=0.38, left=0.09, right=0.97, top=0.93, bottom=0.09)

        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_box)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _update_slider_labels(self):
        day = self.var_int_day.get()
        red = self.var_contact_red.get()
        vacc = self.var_vacc_rate.get()
        self.lbl_int_day.config(text=f"Dia de inicio: {day:.0f}")
        self.lbl_contact_red.config(text=f"Reduccion de contagio (cuarentena): {red:.0f} %")
        self.lbl_vacc.config(text=f"Vacunacion diaria: {vacc:.2f} %")

    def _on_slider_change(self, _value=None):
        self._update_slider_labels()
        if self._suppress_slider_callback:
            return
        self.run_manual_simulation(show_errors=False)

    def on_reset_sliders(self):
        self._suppress_slider_callback = True
        self.var_int_day.set(15.0)
        self.var_contact_red.set(0.0)
        self.var_vacc_rate.set(0.0)
        self._suppress_slider_callback = False
        self._update_slider_labels()
        self.run_manual_simulation(show_errors=False)

    def on_load_csv(self):
        initial_dir = os.path.join(os.getcwd(), "data")
        if not os.path.isdir(initial_dir):
            initial_dir = os.getcwd()
        filepath = filedialog.askopenfilename(
            title="Seleccionar archivo CSV epidemiologico",
            initialdir=initial_dir,
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not filepath:
            return

        try:
            dataset = load_epidemic_csv(filepath)
        except CSVFormatError as exc:
            messagebox.showerror("Archivo CSV invalido", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("Error al cargar CSV", str(exc))
            return

        self.dataset = dataset
        self.var_csv_path.set(os.path.basename(filepath))
        self.on_calibrate_and_simulate_csv()

    def on_calibrate_and_simulate_csv(self):
        if self.dataset is None:
            messagebox.showwarning("Sin datos CSV", "Primero cargue un archivo CSV valido.")
            return

        try:
            method = self.var_interp_method.get()
            rec = interpolate_epidemic_data(
                self.dataset["t_grid"],
                self.dataset["S_raw"],
                self.dataset["I_raw"],
                self.dataset["R_raw"],
                method=method,
            )
            calib = calibrate_sir_parameters(rec["t"], rec["S"], rec["I"], rec["R"])
        except (ValueError, SingularMatrixError) as exc:
            messagebox.showerror("Error de calibracion", str(exc))
            return

        self.reconstructed = rec
        self.calibration = calib

        t_span = float(rec["t"][-1] - rec["t"][0])
        self._suppress_slider_callback = True
        self.var_s0.set(f"{rec['S'][0]:.2f}")
        self.var_i0.set(f"{rec['I'][0]:.2f}")
        self.var_r0.set(f"{rec['R'][0]:.2f}")
        self.var_T.set(f"{t_span:.1f}")
        self.var_beta.set(f"{calib['beta']:.5f}")
        self.var_gamma.set(f"{calib['gamma']:.5f}")
        self.scale_int_day.configure(to=max(1.0, t_span))
        if self.var_int_day.get() > t_span:
            self.var_int_day.set(t_span / 3.0)
        self._suppress_slider_callback = False
        self._update_slider_labels()

        self.run_manual_simulation(show_errors=True)

    def _read_manual_inputs(self):
        S0, I0, R0, T, h = validate_sir_inputs(
            self.var_s0.get(),
            self.var_i0.get(),
            self.var_r0.get(),
            self.var_T.get(),
            self.var_h.get(),
        )
        try:
            beta = float(self.var_beta.get())
            gamma = float(self.var_gamma.get())
        except ValueError as exc:
            raise ValueError("Las tasas beta y gamma deben ser numeros validos.") from exc
        if beta < 0 or gamma < 0:
            raise ValueError("Las tasas beta y gamma no pueden ser negativas.")
        if np.isnan(beta) or np.isnan(gamma) or np.isinf(beta) or np.isinf(gamma):
            raise ValueError("Las tasas beta y gamma deben ser finitas.")

        self.scale_int_day.configure(to=max(1.0, T))
        return S0, I0, R0, T, h, beta, gamma

    def run_manual_simulation(self, show_errors=True):
        try:
            S0, I0, R0, T, h, beta, gamma = self._read_manual_inputs()
            t0 = float(self.reconstructed["t"][0]) if self.reconstructed is not None else 0.0

            sim_base = simulate_sir(S0, I0, R0, beta, gamma, T, h, t0=t0)

            int_day = t0 + self.var_int_day.get()
            factor = 1.0 - (self.var_contact_red.get() / 100.0)
            vacc = self.var_vacc_rate.get() / 100.0

            sim_current = simulate_sir(
                S0,
                I0,
                R0,
                beta,
                gamma,
                T,
                h,
                t0=t0,
                intervention_day=int_day,
                intervention_factor=factor,
                vaccination_rate=vacc,
            )
        except ValueError as exc:
            if show_errors:
                messagebox.showerror("Error en los parametros", str(exc))
            return

        self.sim_base = sim_base
        self.sim_current = sim_current

        t_obs = self.dataset["t_grid"] if self.dataset is not None else None
        i_obs = self.dataset["I_raw"] if self.dataset is not None else None
        self.indicators = compute_indicators(sim_current, beta, gamma, t_obs=t_obs, I_obs=i_obs)

        self._update_kpis()
        self._redraw_plots()

    def _update_kpis(self):
        ind = self.indicators
        self.var_kpi_peak.set(f"{ind['peak_infected']:.1f}")
        self.var_kpi_day.set(f"Dia {ind['peak_day']:.1f}")
        self.var_kpi_beds.set(f"{ind['hospital_beds_5pct']:.1f}")
        r0_val = ind["r0"]
        self.var_kpi_r0.set(f"{r0_val:.2f}" if np.isfinite(r0_val) else "Inf")
        rmse = ind["rmse_infected"]
        self.var_kpi_rmse.set(f"{rmse:.2f}" if rmse is not None else "N/A")
        gaps = self.reconstructed["missing_count"] if self.reconstructed is not None else 0
        self.var_kpi_gaps.set(str(gaps))

    def _redraw_plots(self):
        self.ax_sir.clear()
        self.ax_inf.clear()

        sim = self.sim_current
        base = self.sim_base

        self.ax_sir.plot(sim["t"], sim["S"], label="Susceptibles S(t)", color="#2563eb", linewidth=2)
        self.ax_sir.plot(sim["t"], sim["I"], label="Infectados I(t)", color="#dc2626", linewidth=2)
        self.ax_sir.plot(sim["t"], sim["R"], label="Recuperados R(t)", color="#16a34a", linewidth=2)
        self.ax_sir.set_title("Dinamica completa del modelo SIR (RK4)")
        self.ax_sir.set_ylabel("Poblacion")
        self.ax_sir.grid(True, linestyle="--", alpha=0.4)
        self.ax_sir.legend(loc="upper right", fontsize=8)

        self.ax_inf.plot(
            base["t"],
            base["I"],
            label="Simulacion base (sin intervencion)",
            color="#64748b",
            linestyle="--",
            linewidth=1.5,
        )
        self.ax_inf.plot(
            sim["t"],
            sim["I"],
            label="Simulacion RK4 actual",
            color="#dc2626",
            linewidth=2.2,
        )

        if self.dataset is not None and self.reconstructed is not None:
            t_grid = self.dataset["t_grid"]
            i_raw = self.dataset["I_raw"]
            valid_mask = ~np.isnan(i_raw)
            interp_mask = self.reconstructed["interpolated_mask"]

            self.ax_inf.scatter(
                t_grid[valid_mask],
                i_raw[valid_mask],
                color="#1d4ed8",
                s=26,
                zorder=4,
                label="Datos originales CSV",
            )
            if np.any(interp_mask):
                self.ax_inf.scatter(
                    t_grid[interp_mask],
                    self.reconstructed["I"][interp_mask],
                    color="#f59e0b",
                    marker="D",
                    s=34,
                    zorder=5,
                    label="Datos interpolados",
                )

        int_active = self.var_contact_red.get() > 0 or self.var_vacc_rate.get() > 0
        if int_active:
            t0 = sim["t"][0]
            self.ax_inf.axvline(
                t0 + self.var_int_day.get(),
                color="#0f766e",
                linestyle=":",
                linewidth=1.5,
                label="Inicio intervencion",
            )

        self.ax_inf.set_title("Curva de infectados activos y comparacion con datos")
        self.ax_inf.set_xlabel("Tiempo (dias)")
        self.ax_inf.set_ylabel("Infectados")
        self.ax_inf.grid(True, linestyle="--", alpha=0.4)
        self.ax_inf.legend(loc="upper right", fontsize=8)

        self.canvas.draw_idle()

    def on_export_csv(self):
        if self.sim_current is None:
            messagebox.showwarning("Sin simulacion", "Ejecute una simulacion antes de exportar.")
            return
        filepath = filedialog.asksaveasfilename(
            title="Guardar resultados RK4 como CSV",
            defaultextension=".csv",
            filetypes=[("Archivo CSV", "*.csv")],
        )
        if not filepath:
            return
        try:
            with open(filepath, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["t", "S", "I", "R"])
                for idx in range(len(self.sim_current["t"])):
                    writer.writerow(
                        [
                            f"{self.sim_current['t'][idx]:.6f}",
                            f"{self.sim_current['S'][idx]:.6f}",
                            f"{self.sim_current['I'][idx]:.6f}",
                            f"{self.sim_current['R'][idx]:.6f}",
                        ]
                    )
            messagebox.showinfo("Exportacion exitosa", "La tabla numerica se guardo correctamente.")
        except OSError as exc:
            messagebox.showerror("Error al guardar CSV", str(exc))

    def on_export_png(self):
        filepath = filedialog.asksaveasfilename(
            title="Guardar graficas como PNG",
            defaultextension=".png",
            filetypes=[("Imagen PNG", "*.png")],
        )
        if not filepath:
            return
        try:
            self.figure.savefig(filepath, dpi=200, bbox_inches="tight")
            messagebox.showinfo("Exportacion exitosa", "La imagen PNG se guardo correctamente.")
        except OSError as exc:
            messagebox.showerror("Error al guardar PNG", str(exc))


def launch_app():
    """Inicializa la ventana principal de Tkinter y ejecuta el bucle de eventos."""
    root = tk.Tk()
    EpidemicSimulatorApp(root)
    root.mainloop()
