"""Dynamic acquisition tab for VoltScope Studio."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from config import COUPLING, IEPE_CURRENT_AMPS, SAMPLE_RATE_HZ, get_profile

from .adapters import (
    CsvVoltageImportAdapter,
    NIDaqmxAccelerometerAdapter,
    NIDaqmxVoltageAdapter,
    adapter_for_mode,
)
from .capture_store import save_capture
from .common import DATA_DIR, run_in_thread
from .models import AcquisitionConfig, AcquisitionResult, ChannelConfig
from .plot_hover import PlotHoverReadout


MODE_OPTIONS = [
    NIDaqmxAccelerometerAdapter.mode_name,
    NIDaqmxVoltageAdapter.mode_name,
    CsvVoltageImportAdapter.mode_name,
]


def _ai_sort_key(channel_name: str) -> tuple[str, int]:
    match = re.search(r"(.*/ai)(\d+)$", channel_name)
    if match is None:
        return channel_name, 9999
    return match.group(1), int(match.group(2))


def detect_ni9234_ai_channels() -> list[str]:
    """Return physical AI channels from the first detected NI 9234 module."""
    try:
        from nidaqmx.system import System
    except Exception:
        return []

    try:
        devices = list(System.local().devices)
    except Exception:
        return []

    preferred = [device for device in devices if "9234" in str(getattr(device, "product_type", ""))]
    candidates = preferred or devices
    for device in candidates:
        try:
            channels = [channel.name for channel in device.ai_physical_chans]
        except Exception:
            continue
        channels = sorted(channels, key=_ai_sort_key)
        if channels:
            return channels
    return []


class AcquisitionTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="Root.TFrame", padding=18)
        self._busy = False
        self.adapter = None
        self.prepared_signature: str | None = None
        self.row_models: list[dict[str, object]] = []
        self.preview_figure = Figure(figsize=(8.6, 5.2), dpi=100, constrained_layout=True)
        self.preview_canvas: FigureCanvasTkAgg | None = None
        self.preview_hover_readout: PlotHoverReadout | None = None
        self.rows_canvas: tk.Canvas | None = None
        self.rows_window_id: int | None = None
        self.latest_signal_window: tk.Toplevel | None = None
        self.latest_signal_figure: Figure | None = None
        self.latest_signal_canvas: FigureCanvasTkAgg | None = None
        self.latest_signal_hover_readout: PlotHoverReadout | None = None
        self._build()
        self._load_mounted_acceleration_preset()

    def _build(self) -> None:
        ttk.Label(self, text="Data Acquisition", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            self,
            text=(
                "Configure any NI live acquisition or imported voltage workflow here. "
                "The default mounted preset acquires all four NI 9234 outlets in acceleration units [g] "
                "from the detected NI 9234 module when available. For accelerometer engineering mode, "
                "'Sensitivity / Scale' is mV/g. For voltage workflows, the saved value is raw_volts * scale + offset."
            ),
            style="Subtle.TLabel",
            wraplength=1120,
        ).pack(anchor="w", pady=(4, 14))

        top = ttk.Frame(self, style="Root.TFrame")
        top.pack(fill="x")

        mode_card = ttk.Frame(top, style="Card.TFrame", padding=16)
        mode_card.pack(fill="x")
        ttk.Label(mode_card, text="Acquisition mode", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value=MODE_OPTIONS[0])
        mode_combo = ttk.Combobox(mode_card, textvariable=self.mode_var, values=MODE_OPTIONS, state="readonly", width=28)
        mode_combo.grid(row=1, column=0, sticky="w", pady=(8, 8))
        mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_mode_changed())

        preset_row = ttk.Frame(mode_card, style="Card.TFrame")
        preset_row.grid(row=2, column=0, sticky="ew")
        ttk.Button(preset_row, text="Load Mounted g Preset", command=self._load_mounted_acceleration_preset, style="Accent.TButton").grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Button(preset_row, text="Load Raw Volts Preset", command=self._load_mounted_preset, style="Secondary.TButton").grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Button(
            preset_row,
            text="Use Detected NI 9234 Channels",
            command=self._load_detected_ni9234_channels,
            style="Secondary.TButton",
        ).grid(row=0, column=2, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Button(preset_row, text="Load Generic Voltage Preset", command=self._load_voltage_preset, style="Secondary.TButton").grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(preset_row, text="Add Channel Row", command=self._add_empty_row, style="Secondary.TButton").grid(row=1, column=1, sticky="ew", padx=(0, 8))
        for column_index in range(3):
            preset_row.columnconfigure(column_index, weight=1)

        self.import_card = ttk.Frame(mode_card, style="CardAlt.TFrame", padding=14)
        self.import_card.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        ttk.Label(self.import_card, text="Imported voltage CSV", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        self.import_csv_var = tk.StringVar()
        self.import_time_column_var = tk.StringVar(value="time_s")
        self.import_sample_rate_var = tk.StringVar(value=str(SAMPLE_RATE_HZ))
        self.import_csv_var.trace_add("write", lambda *_args: self.invalidate_setup())
        self.import_time_column_var.trace_add("write", lambda *_args: self.invalidate_setup())
        self.import_sample_rate_var.trace_add("write", lambda *_args: self.invalidate_setup())
        ttk.Entry(self.import_card, textvariable=self.import_csv_var, width=56).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 8), padx=(0, 8))
        ttk.Button(self.import_card, text="Browse CSV", command=self._browse_import_csv, style="Secondary.TButton").grid(row=1, column=2, sticky="ew")
        ttk.Label(self.import_card, text="Time column (blank = generate)", style="CardBody.TLabel").grid(row=2, column=0, sticky="w")
        ttk.Label(self.import_card, text="Fallback sample rate [Hz]", style="CardBody.TLabel").grid(row=2, column=1, sticky="w")
        ttk.Entry(self.import_card, textvariable=self.import_time_column_var, width=24).grid(row=3, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(self.import_card, textvariable=self.import_sample_rate_var, width=18).grid(row=3, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(self.import_card, text="Auto-fill CSV Columns", command=self._autofill_import_rows, style="Secondary.TButton").grid(row=3, column=2, sticky="ew")

        settings_card = ttk.Frame(top, style="Card.TFrame", padding=16)
        settings_card.pack(fill="x", pady=(14, 0))
        ttk.Label(settings_card, text="Global settings", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        self.duration_var = tk.StringVar(value="10")
        self.sample_rate_var = tk.StringVar(value=str(SAMPLE_RATE_HZ))
        self.iepe_var = tk.StringVar(value=str(IEPE_CURRENT_AMPS))
        self.coupling_var = tk.StringVar(value=COUPLING)
        for row_index, (label, variable) in enumerate(
            (
                ("Acquisition time [s]", self.duration_var),
                ("Sample rate [Hz]", self.sample_rate_var),
                ("IEPE current [A]", self.iepe_var),
            ),
            start=1,
        ):
            ttk.Label(settings_card, text=label, style="CardBody.TLabel").grid(row=row_index, column=0, sticky="w", pady=(10, 0))
            ttk.Entry(settings_card, textvariable=variable, width=18).grid(row=row_index, column=1, sticky="ew", padx=(12, 0), pady=(10, 0))
            variable.trace_add("write", lambda *_args: self.invalidate_setup())
        ttk.Label(settings_card, text="Coupling", style="CardBody.TLabel").grid(row=4, column=0, sticky="w", pady=(10, 0))
        coupling_combo = ttk.Combobox(settings_card, textvariable=self.coupling_var, values=["AC", "DC"], state="readonly", width=15)
        coupling_combo.grid(row=4, column=1, sticky="ew", padx=(12, 0), pady=(10, 0))
        coupling_combo.bind("<<ComboboxSelected>>", lambda _event: self.invalidate_setup())

        button_row = ttk.Frame(settings_card, style="Card.TFrame")
        button_row.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(18, 0))
        self.check_button = ttk.Button(button_row, text="Check Setup", command=self.check_setup, style="Secondary.TButton")
        self.check_button.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=(0, 8))
        self.run_button = ttk.Button(button_row, text="Run Acquisition", command=self.run_acquisition, state="disabled", style="Accent.TButton")
        self.run_button.grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Button(button_row, text="Release Setup", command=self.release_setup, style="Danger.TButton").grid(row=0, column=2, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Button(button_row, text="Probe Devices", command=self.probe_devices, style="Secondary.TButton").grid(row=0, column=3, sticky="ew", padx=(0, 8), pady=(0, 8))
        for column_index in range(4):
            button_row.columnconfigure(column_index, weight=1)

        self.status_var = tk.StringVar(value="Mounted g preset loaded. Press Check Setup.")
        ttk.Label(settings_card, textvariable=self.status_var, style="Status.TLabel", wraplength=360).grid(row=6, column=0, columnspan=2, sticky="w", pady=(14, 0))

        self.channel_summary_var = tk.StringVar(value="Configured outlets will appear here.")
        channels_card = ttk.Frame(self, style="Card.TFrame", padding=16)
        channels_card.pack(fill="x", pady=(14, 14))
        ttk.Label(channels_card, text="Channel configuration", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(
            channels_card,
            text=(
                "Use one row per input. For NI live modes, the second column is the physical NI channel. "
                "For imported CSV mode, that same column is the CSV source column name."
            ),
            style="CardBody.TLabel",
            wraplength=1100,
        ).pack(anchor="w", pady=(6, 12))
        ttk.Label(channels_card, textvariable=self.channel_summary_var, style="Status.TLabel", wraplength=1200).pack(anchor="w", pady=(0, 10))
        headings = ttk.Frame(channels_card, style="CardAlt.TFrame", padding=(10, 8))
        headings.pack(fill="x")
        for column, width in (
            ("On", 4),
            ("Label", 12),
            ("Physical channel / CSV column", 24),
            ("Signal type", 14),
            ("Sensitivity / scale", 14),
            ("Offset", 10),
            ("Unit", 8),
            ("Min", 8),
            ("Max", 8),
            ("", 6),
        ):
            ttk.Label(headings, text=column, style="TableHead.TLabel", width=width).pack(side="left", padx=(0, 6))
        rows_shell = ttk.Frame(channels_card, style="Card.TFrame")
        rows_shell.pack(fill="x", pady=(8, 0))
        self.rows_canvas = tk.Canvas(rows_shell, height=360, bg="#19222c", highlightthickness=0, bd=0)
        rows_scrollbar = ttk.Scrollbar(rows_shell, orient="vertical", command=self.rows_canvas.yview)
        self.rows_frame = ttk.Frame(self.rows_canvas, style="Card.TFrame")
        self.rows_window_id = self.rows_canvas.create_window((0, 0), window=self.rows_frame, anchor="nw")
        self.rows_canvas.configure(yscrollcommand=rows_scrollbar.set)
        self.rows_canvas.pack(side="left", fill="x", expand=True)
        rows_scrollbar.pack(side="right", fill="y")
        self.rows_frame.bind("<Configure>", lambda _event: self._refresh_rows_scroll_region())
        self.rows_canvas.bind("<Configure>", self._on_rows_canvas_configure)

        bottom = ttk.Frame(self, style="Root.TFrame")
        bottom.pack(fill="both", expand=True)

        preview_card = ttk.Frame(bottom, style="Card.TFrame", padding=12)
        preview_card.pack(side="left", fill="both", expand=True, padx=(0, 14))
        ttk.Label(preview_card, text="Acquired signals", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(
            preview_card,
            text="After acquisition, this panel shows every enabled channel in its configured unit. The mounted g preset uses detected ai0, ai1, ai2, ai3 channels.",
            style="CardBody.TLabel",
            wraplength=720,
        ).pack(anchor="w", pady=(4, 8))
        self.preview_canvas = FigureCanvasTkAgg(self.preview_figure, master=preview_card)
        self.preview_hover_readout = PlotHoverReadout(self.preview_canvas)
        self.preview_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._show_empty_voltage_preview()

        log_card = ttk.Frame(bottom, style="Card.TFrame", padding=12)
        log_card.pack(side="left", fill="both", expand=True)
        ttk.Label(log_card, text="Acquisition log", style="CardTitle.TLabel").pack(anchor="w")
        self.log = tk.Text(
            log_card,
            height=17,
            wrap="word",
            state="disabled",
            bg="#0b1016",
            fg="#ecf4ff",
            insertbackground="#ecf4ff",
            relief="flat",
            padx=12,
            pady=12,
        )
        self.log.pack(fill="both", expand=True, pady=(10, 0))
        self._refresh_mode_ui()

    def _append(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _log(self, text: str) -> None:
        self.after(0, lambda: self._append(text))

    def _refresh_rows_scroll_region(self) -> None:
        if self.rows_canvas is None:
            return
        self.rows_canvas.configure(scrollregion=self.rows_canvas.bbox("all"))

    def _on_rows_canvas_configure(self, event) -> None:
        if self.rows_canvas is None or self.rows_window_id is None:
            return
        self.rows_canvas.itemconfigure(self.rows_window_id, width=event.width)
        self._refresh_rows_scroll_region()

    def _show_empty_voltage_preview(self) -> None:
        self.preview_figure.clear()
        axis = self.preview_figure.add_subplot(111)
        axis.axis("off")
        axis.text(
            0.5,
            0.56,
            "Run acquisition to show configured signal traces",
            ha="center",
            va="center",
            fontsize=13,
            color="#e9f1f6",
            transform=axis.transAxes,
        )
        axis.text(
            0.5,
            0.44,
            "Mounted g preset: detected NI 9234 ai0, ai1, ai2, ai3",
            ha="center",
            va="center",
            fontsize=10,
            color="#96a6b4",
            transform=axis.transAxes,
        )
        if self.preview_canvas is not None:
            self.preview_canvas.draw_idle()

    def _display_acquisition_result(self, result: AcquisitionResult, csv_path: str) -> None:
        self._plot_acquisition_result(result)
        self._show_latest_signal_window(result, csv_path)

    def _show_latest_signal_window(self, result: AcquisitionResult, csv_path: str) -> None:
        if self.latest_signal_window is None or not self.latest_signal_window.winfo_exists():
            self.latest_signal_window = tk.Toplevel(self)
            self.latest_signal_window.title("VoltScope Studio - Latest Processed Signal")
            width = max(900, min(1280, self.winfo_screenwidth() - 80))
            height = max(620, min(860, self.winfo_screenheight() - 120))
            self.latest_signal_window.geometry(f"{width}x{height}+20+20")
            self.latest_signal_window.configure(bg="#0f151b")
            header = ttk.Frame(self.latest_signal_window, style="Card.TFrame", padding=10)
            header.pack(fill="x")
            ttk.Label(header, text="Latest Processed Signal", style="CardTitle.TLabel").pack(side="left")
            ttk.Label(header, text="Auto-updated after every acquisition/import run", style="Subtle.TLabel").pack(side="left", padx=(12, 0))
            self.latest_signal_figure = Figure(figsize=(11.5, 7.2), dpi=100, constrained_layout=True)
            self.latest_signal_canvas = FigureCanvasTkAgg(self.latest_signal_figure, master=self.latest_signal_window)
            self.latest_signal_hover_readout = PlotHoverReadout(self.latest_signal_canvas)
            self.latest_signal_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        if self.latest_signal_figure is None or self.latest_signal_canvas is None:
            return

        self.latest_signal_figure.clear()
        columns = list(result.series.keys())
        if not columns:
            return
        axes = self.latest_signal_figure.subplots(len(columns), 1, sharex=True)
        axes_list = list(np.atleast_1d(axes))
        time_s = np.asarray(result.time_s, dtype=float)
        max_points = 30000
        step = max(1, int(np.ceil(len(time_s) / max_points)))
        plot_time = time_s[::step]
        for axis, column in zip(axes_list, columns, strict=False):
            values = np.asarray(result.series[column], dtype=float)
            label = result.labels.get(column, column)
            unit = result.units.get(column, "")
            axis.plot(plot_time, values[::step], linewidth=0.9, color="#f0a53a")
            axis.set_ylabel(f"{label}\n[{unit}]", fontsize=8)
            axis.grid(True, alpha=0.26)
            axis.tick_params(axis="both", labelsize=8)
        axes_list[-1].set_xlabel("Time [s]")
        self.latest_signal_figure.suptitle(f"{result.mode} | {csv_path}", fontsize=10)
        self.latest_signal_canvas.draw_idle()
        self.latest_signal_window.deiconify()
        self.latest_signal_window.lift()
        self.latest_signal_window.focus_force()

    def _plot_acquisition_result(self, result: AcquisitionResult) -> None:
        self.preview_figure.clear()
        columns = list(result.series.keys())
        if not columns:
            self._show_empty_voltage_preview()
            return
        axes = self.preview_figure.subplots(len(columns), 1, sharex=True)
        axes_list = list(np.atleast_1d(axes))
        time_s = np.asarray(result.time_s, dtype=float)
        max_points = 12000
        step = max(1, int(np.ceil(len(time_s) / max_points)))
        preview_time = time_s[::step]
        for axis, column in zip(axes_list, columns, strict=False):
            values = np.asarray(result.series[column], dtype=float)
            preview_values = values[::step]
            label = result.labels.get(column, column)
            unit = result.units.get(column, "")
            axis.plot(preview_time, preview_values, linewidth=0.85, color="#f0a53a")
            axis.set_ylabel(f"{label}\n[{unit}]", fontsize=8)
            axis.grid(True, alpha=0.24)
            axis.tick_params(axis="both", labelsize=8)
            if unit != "V":
                axis.set_title("Preview uses saved channel units. Use mounted raw-voltage preset for pure volts.", fontsize=8)
        axes_list[-1].set_xlabel("Time [s]")
        self.preview_figure.suptitle(f"{result.mode} preview: {len(columns)} channel(s)", fontsize=11)
        if self.preview_canvas is not None:
            self.preview_canvas.draw_idle()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.check_button.configure(state=state)
        self.run_button.configure(state=("disabled" if busy or self.prepared_signature is None else "normal"))

    def _on_mode_changed(self) -> None:
        self.invalidate_setup()
        if not self.row_models:
            if self.mode_var.get() == CsvVoltageImportAdapter.mode_name:
                self._add_empty_row()
            elif self.mode_var.get() == NIDaqmxVoltageAdapter.mode_name:
                self._load_voltage_preset()
            else:
                self._load_mounted_preset()
        self._refresh_mode_ui()
        self._update_channel_summary()

    def _refresh_mode_ui(self) -> None:
        mode = self.mode_var.get()
        if mode == CsvVoltageImportAdapter.mode_name:
            self.import_card.grid()
        else:
            self.import_card.grid_remove()

    def _clear_rows(self) -> None:
        for row in self.row_models:
            frame = row["frame"]
            if isinstance(frame, ttk.Frame):
                frame.destroy()
        self.row_models.clear()
        self._update_channel_summary()

    def _add_row(self, defaults: dict[str, object] | None = None) -> None:
        defaults = defaults or {}
        frame = ttk.Frame(self.rows_frame, style="CardAlt.TFrame", padding=(8, 8))
        frame.pack(fill="x", pady=(0, 6))

        variables = {
            "enabled": tk.BooleanVar(value=bool(defaults.get("enabled", True))),
            "label": tk.StringVar(value=str(defaults.get("label", ""))),
            "physical_channel": tk.StringVar(value=str(defaults.get("physical_channel", ""))),
            "signal_type": tk.StringVar(value=str(defaults.get("signal_type", "voltage"))),
            "scale": tk.StringVar(value=str(defaults.get("sensitivity_or_scale", defaults.get("scale", 1.0)))),
            "offset": tk.StringVar(value=str(defaults.get("offset", 0.0))),
            "unit": tk.StringVar(value=str(defaults.get("unit", "V"))),
            "min": tk.StringVar(value=str(defaults.get("min_value", defaults.get("min", -10.0)))),
            "max": tk.StringVar(value=str(defaults.get("max_value", defaults.get("max", 10.0)))),
        }

        ttk.Checkbutton(frame, variable=variables["enabled"], command=self._on_channel_field_changed).pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=variables["label"], width=14).pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=variables["physical_channel"], width=26).pack(side="left", padx=(0, 8))
        signal_type_combo = ttk.Combobox(
            frame,
            textvariable=variables["signal_type"],
            values=["acceleration", "voltage", "voltage_to_g", "custom"],
            state="readonly",
            width=14,
        )
        signal_type_combo.pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=variables["scale"], width=12).pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=variables["offset"], width=10).pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=variables["unit"], width=8).pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=variables["min"], width=8).pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=variables["max"], width=8).pack(side="left", padx=(0, 8))
        ttk.Button(frame, text="Remove", style="Danger.TButton", command=lambda: self._remove_row(model)).pack(side="left")

        model = {"frame": frame, "vars": variables}
        self.row_models.append(model)
        for key, variable in variables.items():
            if key == "enabled":
                continue
            variable.trace_add("write", lambda *_args: self._on_channel_field_changed())
        signal_type_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_channel_field_changed())
        self._update_channel_summary()
        self._refresh_rows_scroll_region()

    def _on_channel_field_changed(self) -> None:
        self._update_channel_summary()
        self.invalidate_setup()

    def _update_channel_summary(self) -> None:
        if not hasattr(self, "channel_summary_var"):
            return
        parts: list[str] = []
        for model in self.row_models:
            variables = model.get("vars")
            if not isinstance(variables, dict):
                continue
            enabled = bool(variables["enabled"].get())
            label = variables["label"].get().strip() or "(unnamed)"
            channel = variables["physical_channel"].get().strip() or "(no channel)"
            unit = variables["unit"].get().strip() or "-"
            prefix = "" if enabled else "OFF "
            parts.append(f"{prefix}{label}: {channel} [{unit}]")
        if parts:
            self.channel_summary_var.set(f"Configured outlets ({len(parts)} rows): " + " | ".join(parts))
        else:
            self.channel_summary_var.set("No outlets configured. Load a preset or add channel rows.")

    def _mounted_channel_names(self) -> tuple[list[str], str]:
        detected = detect_ni9234_ai_channels()
        if len(detected) >= 4:
            return detected[:4], "detected NI 9234"
        profile = get_profile("all_mounted_accelerometers")
        return [str(setting["channel"]) for setting in profile["channel_settings"]], "fallback profile"

    def _add_empty_row(self) -> None:
        self._add_row()
        self.invalidate_setup()

    def _remove_row(self, model: dict[str, object]) -> None:
        frame = model["frame"]
        if isinstance(frame, ttk.Frame):
            frame.destroy()
        if model in self.row_models:
            self.row_models.remove(model)
        self.invalidate_setup()

    def _mounted_defaults(self) -> list[dict[str, object]]:
        profile = get_profile("all_mounted_accelerometers")
        channel_names, _source = self._mounted_channel_names()
        defaults: list[dict[str, object]] = []
        for index, setting in enumerate(profile["channel_settings"]):
            channel_name = channel_names[index] if index < len(channel_names) else str(setting["channel"])
            defaults.append(
                {
                    "label": setting["axis"],
                    "physical_channel": channel_name,
                    "signal_type": setting.get("signal_type", "acceleration"),
                    "sensitivity_or_scale": setting["sensitivity_mv_per_g"],
                    "offset": 0.0,
                    "unit": "g",
                    "min_value": setting["min_accel_g"],
                    "max_value": setting["max_accel_g"],
                    "enabled": True,
                }
            )
        return defaults

    def _mounted_voltage_defaults(self) -> list[dict[str, object]]:
        channel_names, _source = self._mounted_channel_names()
        defaults: list[dict[str, object]] = []
        for channel_name in channel_names[:4]:
            outlet = channel_name.split("/")[-1]
            defaults.append(
                {
                    "label": f"{outlet}_volts",
                    "physical_channel": channel_name,
                    "signal_type": "voltage",
                    "sensitivity_or_scale": 1.0,
                    "offset": 0.0,
                    "unit": "V",
                    "min_value": -5.0,
                    "max_value": 5.0,
                    "enabled": True,
                }
            )
        return defaults

    def _load_mounted_preset(self) -> None:
        self.mode_var.set(NIDaqmxVoltageAdapter.mode_name)
        self.iepe_var.set(str(IEPE_CURRENT_AMPS))
        self.coupling_var.set(COUPLING)
        _channels, source = self._mounted_channel_names()
        self._clear_rows()
        for defaults in self._mounted_voltage_defaults():
            self._add_row(defaults)
        self._refresh_mode_ui()
        self.invalidate_setup(f"Mounted raw-voltage preset loaded from {source}: ai0-ai3, scale 1, offset 0, unit V. Press Check Setup.")

    def _load_mounted_acceleration_preset(self) -> None:
        self.mode_var.set(NIDaqmxAccelerometerAdapter.mode_name)
        self.iepe_var.set(str(IEPE_CURRENT_AMPS))
        self.coupling_var.set(COUPLING)
        _channels, source = self._mounted_channel_names()
        self._clear_rows()
        for defaults in self._mounted_defaults():
            self._add_row(defaults)
        self._refresh_mode_ui()
        self.invalidate_setup(
            f"Mounted g preset loaded from {source}: ai0=triaxial x 4.44 mV/g, ai1=triaxial y 4.44 mV/g, "
            "ai2=monoaxial 10 mV/g, ai3=capacitive 3711D1FA20G SN 2411 99.7 mV/g as external-supply voltage input."
        )

    def _load_detected_ni9234_channels(self) -> None:
        detected = detect_ni9234_ai_channels()
        if len(detected) < 4:
            messagebox.showwarning(
                "NI 9234 channels not detected",
                "NI-DAQmx did not report four NI 9234 analog input channels. "
                "Open the Dependency tab or NI MAX and verify that the cDAQ module is visible.",
            )
            return
        if not self.row_models:
            self._load_mounted_preset()
            return
        for model, channel_name in zip(self.row_models, detected[: len(self.row_models)], strict=False):
            variables = model.get("vars")
            if isinstance(variables, dict):
                variables["physical_channel"].set(channel_name)
        self.invalidate_setup(f"Detected NI 9234 channels applied: {', '.join(detected[:4])}. Press Check Setup.")

    def _load_voltage_preset(self) -> None:
        self.mode_var.set(NIDaqmxVoltageAdapter.mode_name)
        self.iepe_var.set("0")
        self._clear_rows()
        for index in range(4):
            self._add_row(
                {
                    "label": f"signal_{index}",
                    "physical_channel": f"Dev1/ai{index}",
                    "signal_type": "voltage",
                    "sensitivity_or_scale": 1.0,
                    "offset": 0.0,
                    "unit": "V",
                    "min_value": -10.0,
                    "max_value": 10.0,
                    "enabled": True,
                }
            )
        self._refresh_mode_ui()
        self.invalidate_setup("Generic four-channel NI voltage preset loaded. Update physical channel names before use.")

    def _browse_import_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a voltage CSV file",
            initialdir=str(DATA_DIR),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        self.import_csv_var.set(path)
        self.mode_var.set(CsvVoltageImportAdapter.mode_name)
        self._refresh_mode_ui()
        self.invalidate_setup("Imported CSV selected. Review the detected columns and press Check Setup.")

    def _autofill_import_rows(self) -> None:
        csv_path = self.import_csv_var.get().strip()
        if not csv_path:
            messagebox.showwarning("CSV needed", "Select a CSV file first.")
            return
        try:
            header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        except Exception as exc:
            messagebox.showerror("Cannot read CSV", str(exc))
            return
        self.mode_var.set(CsvVoltageImportAdapter.mode_name)
        self._refresh_mode_ui()
        preferred_time = "time_s" if "time_s" in header else next((column for column in header if "time" in column.lower()), "")
        self.import_time_column_var.set(preferred_time)
        self._clear_rows()
        for column in header:
            if column == preferred_time:
                continue
            self._add_row(
                {
                    "label": column,
                    "physical_channel": column,
                    "signal_type": "voltage",
                    "sensitivity_or_scale": 1.0,
                    "offset": 0.0,
                    "unit": "V",
                    "min_value": -10.0,
                    "max_value": 10.0,
                    "enabled": True,
                }
            )
        self.invalidate_setup("Imported CSV columns loaded into the channel table.")

    def invalidate_setup(self, status: str | None = None) -> None:
        self._close_adapter()
        self.prepared_signature = None
        self.run_button.configure(state="disabled")
        self.status_var.set(status or "Setup changed. Press Check Setup before acquisition.")

    def _close_adapter(self) -> None:
        if self.adapter is not None:
            try:
                self.adapter.close()
            except Exception:
                pass
        self.adapter = None

    def current_config(self) -> AcquisitionConfig:
        channels = []
        for model in self.row_models:
            variables = model["vars"]
            if not isinstance(variables, dict):
                continue
            channels.append(
                ChannelConfig(
                    label=variables["label"].get().strip(),
                    physical_channel=variables["physical_channel"].get().strip(),
                    signal_type=variables["signal_type"].get().strip() or "voltage",
                    sensitivity_or_scale=float(variables["scale"].get()),
                    offset=float(variables["offset"].get()),
                    unit=variables["unit"].get().strip() or "V",
                    min_value=float(variables["min"].get()),
                    max_value=float(variables["max"].get()),
                    enabled=bool(variables["enabled"].get()),
                )
            )
        time_column = self.import_time_column_var.get().strip()
        return AcquisitionConfig(
            mode=self.mode_var.get(),
            sample_rate_hz=float(self.sample_rate_var.get()),
            duration_seconds=float(self.duration_var.get()),
            iepe_current_amps=float(self.iepe_var.get()),
            coupling=self.coupling_var.get().strip().upper() or "AC",
            channels=channels,
            import_csv_path=self.import_csv_var.get().strip(),
            import_time_column=time_column,
            import_sample_rate_hz=float(self.import_sample_rate_var.get()),
        )

    def _config_signature(self, config: AcquisitionConfig) -> str:
        return repr(asdict(config))

    def probe_devices(self) -> None:
        if self._busy:
            return

        def worker() -> None:
            self.after(0, lambda: self._set_busy(True))
            mode = self.mode_var.get()
            if mode == CsvVoltageImportAdapter.mode_name:
                self._log("Imported CSV mode does not probe hardware devices.\n")
                self.after(0, lambda: self._set_busy(False))
                return
            try:
                adapter = adapter_for_mode(mode)
                lines = adapter.probe_devices()
                if not lines:
                    self._log("No NI devices were reported by NI-DAQmx.\n")
                else:
                    self._log("\n".join(lines) + "\n")
                adapter.close()
            except Exception as exc:
                self._log(f"ERROR: {exc}\n")
            finally:
                self.after(0, lambda: self._set_busy(False))

        run_in_thread(worker)

    def check_setup(self) -> None:
        if self._busy:
            return
        try:
            config = self.current_config()
        except Exception as exc:
            messagebox.showerror("Invalid configuration", str(exc))
            return

        def worker() -> None:
            self.after(0, lambda: self._set_busy(True))
            try:
                self._close_adapter()
                adapter = adapter_for_mode(config.mode)
                adapter.prepare(config)
                self.adapter = adapter
                self.prepared_signature = self._config_signature(config)
                self._log(f"PASS: Prepared mode '{config.mode}' with {len([channel for channel in config.channels if channel.enabled])} enabled channels.\n")
                if config.mode == CsvVoltageImportAdapter.mode_name:
                    self.after(0, lambda: self.status_var.set("Imported CSV validated and ready to process."))
                else:
                    self.after(0, lambda: self.status_var.set("Setup checked and pre-armed. Run Acquisition is ready."))
                self.after(0, lambda: self.run_button.configure(state="normal"))
            except Exception as exc:
                self._close_adapter()
                self.prepared_signature = None
                self._log(f"ERROR: {exc}\n")
                self.after(0, lambda: self.status_var.set("Setup check failed. Review the settings and try again."))
                self.after(0, lambda: messagebox.showerror("Setup failed", str(exc)))
            finally:
                self.after(0, lambda: self._set_busy(False))

        run_in_thread(worker)

    def run_acquisition(self) -> None:
        if self._busy or self.adapter is None or self.prepared_signature is None:
            return
        try:
            config = self.current_config()
        except Exception as exc:
            messagebox.showerror("Invalid configuration", str(exc))
            return
        if self._config_signature(config) != self.prepared_signature:
            self.invalidate_setup()
            messagebox.showwarning("Setup changed", "Press Check Setup again before acquisition.")
            return

        def worker() -> None:
            self.after(0, lambda: self._set_busy(True))
            adapter = self.adapter
            should_rearm = config.mode in {
                NIDaqmxAccelerometerAdapter.mode_name,
                NIDaqmxVoltageAdapter.mode_name,
            }
            try:
                click_time = time.perf_counter()
                adapter.start()
                start_delay_ms = (time.perf_counter() - click_time) * 1000.0
                if config.mode != CsvVoltageImportAdapter.mode_name:
                    self._log(f"Acquisition started after {start_delay_ms:.1f} ms.\n")
                result = adapter.read()
                manifest = save_capture(result, config)
                sample_clock_duration = len(result.time_s) / config.sample_rate_hz if config.sample_rate_hz > 0 else 0.0
                self.after(
                    0,
                    lambda acquisition_result=result, csv_path=str(manifest.csv_path): self._display_acquisition_result(
                        acquisition_result,
                        csv_path,
                    ),
                )
                self._log(f"Saved CSV: {manifest.csv_path}\n")
                self._log(
                    f"Requested duration: {config.duration_seconds:.8g} s | "
                    f"sample-clock duration: {sample_clock_duration:.8g} s | "
                    f"samples/channel: {len(result.time_s)}\n"
                )
                for channel in manifest.channels:
                    self._log(f"Saved preview: {channel.preview_path}\n")
                self.after(
                    0,
                    lambda duration=sample_clock_duration: self.status_var.set(
                        f"Acquisition complete: {duration:.8g} s of samples saved. The analysis tab can load this capture immediately."
                    ),
                )
                self.after(0, lambda: self.winfo_toplevel().event_generate("<<VoltScopeCaptureSaved>>", when="tail"))
            except Exception as exc:
                self._log(f"ERROR: {exc}\n")
                self.after(0, lambda: self.status_var.set("Acquisition failed. Review the log and check the hardware setup."))
                self.after(0, lambda: messagebox.showerror("Acquisition failed", str(exc)))
                should_rearm = False
            finally:
                try:
                    adapter.close()
                except Exception:
                    pass
                self.adapter = None
                self.prepared_signature = None
                self.after(0, lambda: self.run_button.configure(state="disabled"))
                self.after(0, lambda: self._set_busy(False))
                if should_rearm:
                    self.after(0, lambda: self.status_var.set("Re-arming setup for the next run..."))
                    self.after(0, self.check_setup)

        run_in_thread(worker)

    def release_setup(self) -> None:
        self._close_adapter()
        self.prepared_signature = None
        self.run_button.configure(state="disabled")
        self.status_var.set("Setup released. Press Check Setup before the next acquisition.")
        self._append("Setup released.\n")
