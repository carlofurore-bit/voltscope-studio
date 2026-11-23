"""Large-format analysis tab for historical tests, captures, and manual CSV signals."""
from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy.signal import butter, correlate, fftconvolve, filtfilt, find_peaks, spectrogram, windows
from scipy.stats import kurtosis, skew

from signal_utils import compute_fft

from .capture_store import IndexedSignal, index_csv_signals, index_historical_tests, index_saved_captures
from .common import DATA_DIR, OUTPUT_DIR, PROJECT_ROOT, slugify, timestamp_id
from .plot_hover import PlotHoverReadout


MAX_PLOT_FREQUENCY_HZ = 10000.0
WORKSPACE_TIME = "Time-Variant Graph"
WORKSPACE_FFT = "FFT Graph"
WORKSPACE_SPECTROGRAM = "Spectrogram"
WORKSPACE_CROSS_CORRELATION = "Cross-Correlation"


class ScrollableSidebar(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="Card.TFrame")
        self.canvas = tk.Canvas(self, bg="#19222c", highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.interior = ttk.Frame(self.canvas, style="Card.TFrame", padding=14)
        self.window_id = self.canvas.create_window((0, 0), window=self.interior, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.interior.bind("<Configure>", self._on_interior_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_mousewheel)
        self.canvas.bind("<Leave>", self._unbind_mousewheel)

    def _on_interior_configure(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def _bind_mousewheel(self, _event=None) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_mousewheel(self, _event=None) -> None:
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event) -> None:
        delta = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(delta, "units")


class AnalysisTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="Root.TFrame", padding=(8, 8, 8, 6))
        self.library: list[IndexedSignal] = []
        self.manual_csv: Path | None = None
        self.manual_png: Path | None = None
        self.analysis_root_dir = PROJECT_ROOT
        self.analysis_data_dir = DATA_DIR
        self.analysis_output_dir = OUTPUT_DIR
        self.crop_export_dir = OUTPUT_DIR / "cropped_exports"
        self.figure = Figure(figsize=(15.5, 10.0), dpi=110, constrained_layout=True)
        self.primary_ax = self.figure.add_subplot(111)
        self.secondary_ax = None
        self.canvas: FigureCanvasTkAgg | None = None
        self.hover_readout: PlotHoverReadout | None = None
        self.toolbar: NavigationToolbar2Tk | None = None
        self.result_tree: ttk.Treeview | None = None
        self.latest_result_rows: list[tuple[str, str]] = []
        self.plot_scroll_canvas: tk.Canvas | None = None
        self.plot_scrollbar: ttk.Scrollbar | None = None
        self.plot_inner: ttk.Frame | None = None
        self.plot_window_id: int | None = None
        self.plot_canvas_height_px = 760
        self.current_plot_count = 1
        self.latest_period_data: dict[str, object] | None = None
        self._build()
        self.after(0, self._bind_events)
        self.refresh_library()

    def _bind_events(self) -> None:
        self.winfo_toplevel().bind("<<VoltScopeCaptureSaved>>", lambda _event: self.refresh_library(), add="+")

    def _build(self) -> None:
        self._build_variables()

        title_row = ttk.Frame(self, style="Root.TFrame")
        title_row.pack(fill="x", pady=(0, 6))
        ttk.Label(title_row, text="Data Analysis", style="CardTitle.TLabel").pack(side="left")
        ttk.Label(
            title_row,
            text="Large plots with one subplot per scroll page",
            style="Subtle.TLabel",
        ).pack(side="left", padx=(12, 0))

        body = ttk.Frame(self, style="Root.TFrame")
        body.pack(fill="both", expand=True)

        sidebar = ScrollableSidebar(body)
        sidebar.pack(side="left", fill="y")
        side = sidebar.interior
        self._build_signal_library(side)
        self._build_workspace_bar(side)
        self._build_action_bar(side)
        self._build_cross_correlation_controls(side)
        self._build_manual_import(side)
        self._build_peak_controls(side)
        self._build_window_controls(side)
        self._build_frequency_controls(side)
        self._build_results_panel(side)

        plot_zone = ttk.Frame(body, style="Card.TFrame", padding=8)
        plot_zone.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self._build_crop_macro_panel(plot_zone)
        self._build_visible_results_strip(plot_zone)
        self._build_scrollable_plot_canvas(plot_zone)

        self.status_var = tk.StringVar(value="Select a signal in the library or load a manual CSV/PNG.")
        ttk.Label(self, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w", pady=(4, 0))
        self._show_empty_state()

    def choose_analysis_workspace(self) -> None:
        path = filedialog.askdirectory(
            title="Choose VoltScope workspace folder containing data and output folders",
            initialdir=str(self.analysis_root_dir),
        )
        if not path:
            return
        root = Path(path)
        data_dir = root / "data"
        output_dir = root / "output"
        if not data_dir.exists():
            data_dir = root
        if not output_dir.exists():
            output_dir = root / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_root_dir = root
        self.analysis_data_dir = data_dir
        self.analysis_output_dir = output_dir
        self.crop_export_dir = output_dir / "cropped_exports"
        self.crop_export_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_workspace_var.set(f"Workspace: {root}\nCSV folder: {data_dir}\nOutput folder: {output_dir}")
        self.crop_export_folder_var.set(f"Crop export folder: {self.crop_export_dir}")
        self.refresh_library()
        self.status_var.set(f"Workspace changed to {root}.")

    def choose_csv_folder(self) -> None:
        path = filedialog.askdirectory(
            title="Choose folder containing CSV files",
            initialdir=str(self.analysis_data_dir),
        )
        if not path:
            return
        data_dir = Path(path)
        output_dir = data_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_root_dir = data_dir
        self.analysis_data_dir = data_dir
        self.analysis_output_dir = output_dir
        self.crop_export_dir = output_dir / "cropped_exports"
        self.crop_export_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_workspace_var.set(f"Workspace: {data_dir}\nCSV folder: {data_dir}\nOutput folder: {output_dir}")
        self.crop_export_folder_var.set(f"Crop export folder: {self.crop_export_dir}")
        self.refresh_library()
        self.status_var.set(f"CSV folder changed to {data_dir}.")

    def choose_crop_export_folder(self) -> None:
        path = filedialog.askdirectory(
            title="Choose folder where cropped graphs and CSVs will be saved",
            initialdir=str(self.crop_export_dir),
        )
        if not path:
            return
        self.crop_export_dir = Path(path)
        self.crop_export_dir.mkdir(parents=True, exist_ok=True)
        self.crop_export_folder_var.set(f"Crop export folder: {self.crop_export_dir}")
        self.status_var.set(f"Crop exports will be saved under {self.crop_export_dir}.")

    def _build_scrollable_plot_canvas(self, plot_zone: ttk.Frame) -> None:
        plot_viewport = ttk.Frame(plot_zone, style="Card.TFrame")
        plot_viewport.pack(fill="both", expand=True)
        self.plot_scroll_canvas = tk.Canvas(plot_viewport, bg="#19222c", highlightthickness=0, bd=0)
        self.plot_scrollbar = ttk.Scrollbar(plot_viewport, orient="vertical", command=self.plot_scroll_canvas.yview)
        self.plot_inner = ttk.Frame(self.plot_scroll_canvas, style="Card.TFrame")
        self.plot_window_id = self.plot_scroll_canvas.create_window((0, 0), window=self.plot_inner, anchor="nw")
        self.plot_scroll_canvas.configure(yscrollcommand=self.plot_scrollbar.set)
        self.plot_scroll_canvas.pack(side="left", fill="both", expand=True)
        self.plot_scrollbar.pack(side="right", fill="y")
        self.plot_inner.bind("<Configure>", self._on_plot_inner_configure)
        self.plot_scroll_canvas.bind("<Configure>", self._on_plot_scroll_configure)
        self.plot_scroll_canvas.bind("<Enter>", lambda _event: self.plot_scroll_canvas.bind_all("<MouseWheel>", self._on_plot_mousewheel))
        self.plot_scroll_canvas.bind("<Leave>", lambda _event: self.plot_scroll_canvas.unbind_all("<MouseWheel>"))

        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_inner)
        self.hover_readout = PlotHoverReadout(self.canvas)
        canvas_widget = self.canvas.get_tk_widget()
        canvas_widget.pack(fill="x", expand=False)

    def _on_plot_inner_configure(self, _event=None) -> None:
        if self.plot_scroll_canvas is not None:
            self.plot_scroll_canvas.configure(scrollregion=self.plot_scroll_canvas.bbox("all"))

    def _on_plot_scroll_configure(self, event) -> None:
        if self.plot_scroll_canvas is None or self.plot_window_id is None or self.canvas is None:
            return
        width = max(int(event.width), 900)
        self.plot_scroll_canvas.itemconfigure(self.plot_window_id, width=event.width)
        visible_height = max(int(event.height), 320)
        page_height = max(360, visible_height - 6)
        self.plot_canvas_height_px = page_height * max(1, self.current_plot_count)
        canvas_widget = self.canvas.get_tk_widget()
        canvas_widget.configure(width=width, height=self.plot_canvas_height_px)
        self.figure.set_size_inches(width / self.figure.dpi, self.plot_canvas_height_px / self.figure.dpi, forward=True)
        self.canvas.draw_idle()
        self.plot_scroll_canvas.configure(scrollregion=self.plot_scroll_canvas.bbox("all"))

    def _on_plot_mousewheel(self, event) -> None:
        if self.plot_scroll_canvas is not None:
            delta = -1 if event.delta > 0 else 1
            self.plot_scroll_canvas.yview_scroll(delta, "units")

    def _build_variables(self) -> None:
        self.workspace_var = tk.StringVar(value=WORKSPACE_TIME)
        self.result_summary_var = tk.StringVar(value="Results will appear here after you run grading, autocorrelation, FFT, or peak detection.")
        self.manual_info_var = tk.StringVar(value="No manual CSV loaded.")
        self.manual_png_info_var = tk.StringVar(value="No PNG graph loaded.")
        self.manual_column_var = tk.StringVar()
        self.manual_time_var = tk.StringVar()
        self.manual_scale_var = tk.StringVar(value="1.0")
        self.manual_offset_var = tk.StringVar(value="0.0")
        self.manual_unit_var = tk.StringVar(value="V")
        self.manual_sample_rate_var = tk.StringVar(value="51200")
        self.analysis_workspace_var = tk.StringVar(value=f"Workspace: {self.analysis_root_dir}")
        self.crop_export_folder_var = tk.StringVar(value=f"Crop export folder: {self.crop_export_dir}")

        self.crop_start_var = tk.StringVar(value="0")
        self.crop_end_var = tk.StringVar(value="10")
        self.use_crop_var = tk.BooleanVar(value=False)
        self.crop_info_var = tk.StringVar(value="FULL SIGNAL ACTIVE. Enter A/B seconds and press Crop And Show to analyze only that range.")

        self.peak_count_var = tk.StringVar(value="10")
        self.peak_prominence_var = tk.StringVar(value="")
        self.peak_distance_var = tk.StringVar(value="")
        self.cross_template_signal_var = tk.StringVar()
        self.cross_search_signal_var = tk.StringVar()
        self.cross_template_start_var = tk.StringVar(value="0")
        self.cross_template_duration_var = tk.StringVar(value="20")
        self.cross_min_correlation_var = tk.StringVar(value="0.2")

        self.window_method_var = tk.StringVar(value="Hanning/Hann")
        self.kaiser_beta_var = tk.StringVar(value="8.6")

        self.spectrogram_scale_var = tk.StringVar(value="Global fixed maximum")
        self.global_reference_db_var = tk.StringVar(value="-35")
        self.use_recommended_threshold_var = tk.BooleanVar(value=False)
        self.presence_threshold_var = tk.StringVar(value="0.20")
        self.fft_amplitude_gate_var = tk.StringVar(value="0.2")
        self.merge_width_hz_var = tk.StringVar(value="25")
        self.max_frequency_hz_var = tk.StringVar(value=str(int(MAX_PLOT_FREQUENCY_HZ)))
        self.use_frequency_window_var = tk.BooleanVar(value=False)
        self.window_low_hz_var = tk.StringVar(value="0")
        self.window_high_hz_var = tk.StringVar(value=str(int(MAX_PLOT_FREQUENCY_HZ)))
        self.remove_dc_var = tk.BooleanVar(value=True)
        self.use_butterworth_filter_var = tk.BooleanVar(value=False)
        self.filter_mode_var = tk.StringVar(value="Band-pass")
        self.filter_low_hz_var = tk.StringVar(value="10")
        self.filter_high_hz_var = tk.StringVar(value=str(int(MAX_PLOT_FREQUENCY_HZ)))

    def _build_signal_library(self, side: ttk.Frame) -> None:
        ttk.Label(side, text="Signal library", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(side, text="Historical tests and saved captures", style="CardBody.TLabel").pack(anchor="w", pady=(4, 8))
        workspace_card = ttk.Frame(side, style="CardAlt.TFrame", padding=10)
        workspace_card.pack(fill="x", pady=(0, 10))
        ttk.Label(workspace_card, text="Portable workspace", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(workspace_card, textvariable=self.analysis_workspace_var, style="CardBody.TLabel", wraplength=300).pack(anchor="w", pady=(5, 6))
        ttk.Button(
            workspace_card,
            text="Choose Workspace Folder",
            command=self.choose_analysis_workspace,
            style="Secondary.TButton",
        ).pack(fill="x", pady=(0, 6))
        ttk.Button(
            workspace_card,
            text="Choose CSV Folder",
            command=self.choose_csv_folder,
            style="Secondary.TButton",
        ).pack(fill="x", pady=(0, 6))
        ttk.Button(
            workspace_card,
            text="Select Folder For Crops",
            command=self.choose_crop_export_folder,
            style="Accent.TButton",
        ).pack(fill="x")
        self.listbox = tk.Listbox(
            side,
            width=34,
            height=16,
            exportselection=False,
            bg="#0b1016",
            fg="#ecf4ff",
            selectbackground="#f0a53a",
            selectforeground="#0f151b",
            relief="flat",
        )
        self.listbox.pack(fill="x")
        self.listbox.bind("<<ListboxSelect>>", lambda _event: self.show_selected_signal())
        ttk.Button(side, text="Refresh Library", command=self.refresh_library, style="Secondary.TButton").pack(fill="x", pady=(10, 6))
        ttk.Button(side, text="Clear Manual CSV", command=self.clear_manual_csv, style="Secondary.TButton").pack(fill="x")

    def _build_manual_import(self, side: ttk.Frame) -> None:
        manual_card = ttk.Frame(side, style="CardAlt.TFrame", padding=12)
        manual_card.pack(fill="x", pady=(14, 0))
        ttk.Label(manual_card, text="Manual import", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(manual_card, text="CSV data for calculations", style="CardBody.TLabel").grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 0),
        )
        ttk.Label(manual_card, textvariable=self.manual_info_var, style="CardBody.TLabel", wraplength=300).grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(4, 8),
        )
        ttk.Button(manual_card, text="Load Manual CSV", command=self.load_manual_csv, style="Accent.TButton").grid(
            row=3,
            column=0,
            columnspan=2,
            sticky="ew",
        )
        for label, row, column in (
            ("Signal column", 4, 0),
            ("Time column", 4, 1),
            ("Scale", 6, 0),
            ("Offset", 6, 1),
            ("Unit", 8, 0),
            ("Fallback Fs [Hz]", 8, 1),
        ):
            ttk.Label(manual_card, text=label, style="CardBody.TLabel").grid(row=row, column=column, sticky="w", pady=(8, 0), padx=(0, 8))
        self.manual_column_combo = ttk.Combobox(manual_card, textvariable=self.manual_column_var, state="readonly", width=18)
        self.manual_time_combo = ttk.Combobox(manual_card, textvariable=self.manual_time_var, state="readonly", width=18)
        self.manual_column_combo.grid(row=5, column=0, sticky="ew", padx=(0, 8))
        self.manual_time_combo.grid(row=5, column=1, sticky="ew")
        ttk.Entry(manual_card, textvariable=self.manual_scale_var, width=14).grid(row=7, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(manual_card, textvariable=self.manual_offset_var, width=14).grid(row=7, column=1, sticky="ew")
        ttk.Entry(manual_card, textvariable=self.manual_unit_var, width=14).grid(row=9, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(manual_card, textvariable=self.manual_sample_rate_var, width=14).grid(row=9, column=1, sticky="ew")
        ttk.Separator(manual_card).grid(row=10, column=0, columnspan=2, sticky="ew", pady=(12, 10))
        ttk.Label(manual_card, text="Manual PNG graph viewer", style="CardTitle.TLabel").grid(
            row=11,
            column=0,
            columnspan=2,
            sticky="w",
        )
        ttk.Label(manual_card, textvariable=self.manual_png_info_var, style="CardBody.TLabel", wraplength=300).grid(
            row=12,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 8),
        )
        ttk.Button(manual_card, text="Open Graph PNG", command=self.load_manual_png, style="Accent.TButton").grid(
            row=13,
            column=0,
            columnspan=2,
            sticky="ew",
        )
        ttk.Button(manual_card, text="Clear Graph PNG", command=self.clear_manual_png, style="Secondary.TButton").grid(
            row=14,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )
        manual_card.columnconfigure(0, weight=1)
        manual_card.columnconfigure(1, weight=1)

    def _build_crop_controls(self, side: ttk.Frame) -> None:
        crop_card = ttk.Frame(side, style="CardAlt.TFrame", padding=12)
        crop_card.pack(fill="x", pady=(14, 0))
        ttk.Label(crop_card, text="Crop Segment", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(crop_card, textvariable=self.crop_info_var, style="CardBody.TLabel", wraplength=300).grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 8),
        )
        ttk.Label(crop_card, text="Start A [s]", style="CardBody.TLabel").grid(row=2, column=0, sticky="w", padx=(0, 8))
        ttk.Label(crop_card, text="End B [s]", style="CardBody.TLabel").grid(row=2, column=1, sticky="w")
        ttk.Entry(crop_card, textvariable=self.crop_start_var, width=12).grid(row=3, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(crop_card, textvariable=self.crop_end_var, width=12).grid(row=3, column=1, sticky="ew")
        ttk.Checkbutton(crop_card, text="Use crop for analysis", variable=self.use_crop_var).grid(
            row=4,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(8, 0),
        )
        ttk.Button(crop_card, text="Crop Segment", command=self.crop_and_show_signal, style="Accent.TButton").grid(
            row=5,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )
        ttk.Button(crop_card, text="Detect Peaks On Crop", command=self.identify_crop_peaks, style="Secondary.TButton").grid(
            row=6,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )
        ttk.Button(crop_card, text="Window Peaks On Crop", command=self.identify_crop_window_peaks, style="Secondary.TButton").grid(
            row=7,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )
        ttk.Button(crop_card, text="Autocorrelation On Crop", command=self.autocorrelation_on_crop, style="Secondary.TButton").grid(
            row=8,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )
        ttk.Button(crop_card, text="Clear Crop", command=self.clear_crop, style="Secondary.TButton").grid(
            row=9,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )
        crop_card.columnconfigure(0, weight=1)
        crop_card.columnconfigure(1, weight=1)

    def _build_crop_macro_panel(self, plot_zone: ttk.Frame) -> None:
        panel = ttk.Frame(plot_zone, style="Crop.TFrame", padding=(14, 10))
        panel.pack(fill="x", pady=(0, 8))

        left = ttk.Frame(panel, style="Crop.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        ttk.Label(left, text="CROP SEGMENT", style="CropTitle.TLabel").pack(anchor="w")
        ttk.Label(
            left,
            text="Choose exactly which seconds of the signal will be plotted, exported, graded, FFT'd, windowed, and peak-detected.",
            style="CropBody.TLabel",
            wraplength=420,
        ).pack(anchor="w", pady=(2, 0))
        ttk.Label(left, textvariable=self.crop_info_var, style="CropStatus.TLabel", wraplength=460).pack(anchor="w", pady=(5, 0))
        ttk.Label(left, textvariable=self.crop_export_folder_var, style="CropStatus.TLabel", wraplength=460).pack(anchor="w", pady=(5, 0))

        fields = ttk.Frame(panel, style="Crop.TFrame")
        fields.grid(row=0, column=1, sticky="ew", padx=(0, 12))
        ttk.Label(fields, text="Start A [s]", style="CropBody.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Label(fields, text="End B [s]", style="CropBody.TLabel").grid(row=0, column=1, sticky="w", padx=(0, 8))
        ttk.Entry(fields, textvariable=self.crop_start_var, width=13).grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(fields, textvariable=self.crop_end_var, width=13).grid(row=1, column=1, sticky="ew", padx=(0, 8))
        ttk.Checkbutton(
            fields,
            text="Use this range for all analysis",
            variable=self.use_crop_var,
            command=self.toggle_crop_scope,
            style="Crop.TCheckbutton",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
        fields.columnconfigure(0, weight=1)
        fields.columnconfigure(1, weight=1)

        actions = ttk.Frame(panel, style="Crop.TFrame")
        actions.grid(row=0, column=2, sticky="ew")
        ttk.Button(actions, text="Crop Segment", command=self.crop_and_show_signal, style="CropAction.TButton").grid(
            row=0,
            column=0,
            sticky="ew",
            padx=(0, 8),
            pady=(0, 6),
        )
        ttk.Button(actions, text="Window Peaks", command=self.identify_crop_window_peaks, style="CropAction.TButton").grid(
            row=0,
            column=1,
            sticky="ew",
            pady=(0, 6),
        )
        ttk.Button(actions, text="Detect Peaks", command=self.identify_crop_peaks, style="CropSecondary.TButton").grid(
            row=1,
            column=0,
            sticky="ew",
            padx=(0, 8),
        )
        ttk.Button(actions, text="Autocorr Crop", command=self.autocorrelation_on_crop, style="CropSecondary.TButton").grid(
            row=1,
            column=1,
            sticky="ew",
        )
        ttk.Button(actions, text="Return To Full Signal", command=self.clear_crop, style="CropSecondary.TButton").grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(6, 0),
        )
        ttk.Button(actions, text="Select Folder", command=self.choose_crop_export_folder, style="CropSecondary.TButton").grid(
            row=3,
            column=0,
            sticky="ew",
            padx=(0, 8),
            pady=(6, 0),
        )
        ttk.Button(actions, text="Export Cropped Segment", command=self.export_crop_to_folder, style="CropAction.TButton").grid(
            row=3,
            column=1,
            sticky="ew",
            pady=(6, 0),
        )
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)

        panel.columnconfigure(0, weight=3)
        panel.columnconfigure(1, weight=1)
        panel.columnconfigure(2, weight=2)

    def _build_peak_controls(self, side: ttk.Frame) -> None:
        peak_card = ttk.Frame(side, style="CardAlt.TFrame", padding=12)
        peak_card.pack(fill="x", pady=(14, 0))
        ttk.Label(peak_card, text="Peak detection", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(peak_card, text="Top peaks to show", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(peak_card, textvariable=self.peak_count_var).pack(fill="x", pady=(4, 0))
        ttk.Label(peak_card, text="Min prominence (blank = automatic)", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(peak_card, textvariable=self.peak_prominence_var).pack(fill="x", pady=(4, 0))
        ttk.Label(peak_card, text="Min distance [samples/bins]", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(peak_card, textvariable=self.peak_distance_var).pack(fill="x", pady=(4, 0))

    def _build_window_controls(self, side: ttk.Frame) -> None:
        window_card = ttk.Frame(side, style="CardAlt.TFrame", padding=12)
        window_card.pack(fill="x", pady=(14, 0))
        ttk.Label(window_card, text="One-period windowing", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Combobox(
            window_card,
            textvariable=self.window_method_var,
            values=["Rectangular", "Hanning/Hann", "Flat top", "Kaiser-Bessel"],
            state="readonly",
        ).pack(fill="x", pady=(8, 0))
        ttk.Label(window_card, text="Kaiser beta", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(window_card, textvariable=self.kaiser_beta_var).pack(fill="x", pady=(4, 0))

    def _build_frequency_controls(self, side: ttk.Frame) -> None:
        freq_card = ttk.Frame(side, style="CardAlt.TFrame", padding=12)
        freq_card.pack(fill="x", pady=(14, 0))
        ttk.Label(freq_card, text="Frequency analysis", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(freq_card, text="FFT amplitude gate", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(freq_card, textvariable=self.fft_amplitude_gate_var).pack(fill="x", pady=(4, 0))
        ttk.Label(freq_card, text="Merge nearby components [Hz]", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(freq_card, textvariable=self.merge_width_hz_var).pack(fill="x", pady=(4, 0))
        ttk.Label(freq_card, text="Max displayed frequency [Hz]", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(freq_card, textvariable=self.max_frequency_hz_var).pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(freq_card, text="Limit selected FFT frequencies", variable=self.use_frequency_window_var).pack(anchor="w", pady=(10, 0))

        freq_window = ttk.Frame(freq_card, style="CardAlt.TFrame")
        freq_window.pack(fill="x", pady=(4, 0))
        ttk.Label(freq_window, text="Low [Hz]", style="CardBody.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(freq_window, text="High [Hz]", style="CardBody.TLabel").grid(row=0, column=1, sticky="w")
        ttk.Entry(freq_window, textvariable=self.window_low_hz_var, width=12).grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(freq_window, textvariable=self.window_high_hz_var, width=12).grid(row=1, column=1, sticky="ew")
        freq_window.columnconfigure(0, weight=1)
        freq_window.columnconfigure(1, weight=1)

        ttk.Checkbutton(freq_card, text="Remove DC offset", variable=self.remove_dc_var).pack(anchor="w", pady=(10, 0))
        ttk.Checkbutton(freq_card, text="Use zero-phase Butterworth filter", variable=self.use_butterworth_filter_var).pack(anchor="w", pady=(6, 0))
        ttk.Combobox(
            freq_card,
            textvariable=self.filter_mode_var,
            values=["Low-pass", "High-pass", "Band-pass"],
            state="readonly",
        ).pack(fill="x", pady=(6, 0))
        filter_limits = ttk.Frame(freq_card, style="CardAlt.TFrame")
        filter_limits.pack(fill="x", pady=(4, 0))
        ttk.Label(filter_limits, text="Low cutoff [Hz]", style="CardBody.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(filter_limits, text="High cutoff [Hz]", style="CardBody.TLabel").grid(row=0, column=1, sticky="w")
        ttk.Entry(filter_limits, textvariable=self.filter_low_hz_var, width=12).grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(filter_limits, textvariable=self.filter_high_hz_var, width=12).grid(row=1, column=1, sticky="ew")
        filter_limits.columnconfigure(0, weight=1)
        filter_limits.columnconfigure(1, weight=1)

        ttk.Label(freq_card, text="Jet scale mode", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            freq_card,
            textvariable=self.spectrogram_scale_var,
            values=["Relative to signal", "Global fixed maximum"],
            state="readonly",
        ).pack(fill="x", pady=(4, 0))
        ttk.Label(freq_card, text="Global max reference [dB]", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(freq_card, textvariable=self.global_reference_db_var).pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(freq_card, text="Use recommended time-presence threshold", variable=self.use_recommended_threshold_var).pack(
            anchor="w",
            pady=(8, 0),
        )
        ttk.Label(freq_card, text="Manual time-presence threshold [0-1]", style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Entry(freq_card, textvariable=self.presence_threshold_var).pack(fill="x", pady=(4, 0))

    def _build_workspace_bar(self, plot_zone: ttk.Frame) -> None:
        workspace_bar = ttk.Frame(plot_zone, style="CardAlt.TFrame", padding=12)
        workspace_bar.pack(fill="x", pady=(14, 0))
        ttk.Label(workspace_bar, text="Workspace", style="CardTitle.TLabel").pack(anchor="w")
        for workspace in (WORKSPACE_TIME, WORKSPACE_FFT, WORKSPACE_SPECTROGRAM, WORKSPACE_CROSS_CORRELATION):
            ttk.Button(
                workspace_bar,
                text=workspace,
                command=lambda selected=workspace: self.set_workspace(selected),
                style="Accent.TButton" if workspace == WORKSPACE_TIME else "Secondary.TButton",
            ).pack(fill="x", pady=(8, 0))
        self.workspace_label_var = tk.StringVar(value=f"Workspace: {WORKSPACE_TIME}")
        ttk.Label(workspace_bar, textvariable=self.workspace_label_var, style="CardBody.TLabel").pack(anchor="w", pady=(8, 0))

    def _build_action_bar(self, plot_zone: ttk.Frame) -> None:
        action_bar = ttk.Frame(plot_zone, style="CardAlt.TFrame", padding=12)
        action_bar.pack(fill="x", pady=(14, 0))
        ttk.Label(action_bar, text="Analysis actions", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Button(action_bar, text="Signal Grading", command=self.compute_signal_grading, style="Accent.TButton").pack(fill="x", pady=(8, 0))
        ttk.Button(action_bar, text="Autocorrelation + Period", command=self.compute_autocorrelation_period, style="Secondary.TButton").pack(fill="x", pady=(8, 0))
        ttk.Button(action_bar, text="Identify Peaks", command=self.identify_peaks, style="Secondary.TButton").pack(fill="x", pady=(8, 0))
        ttk.Button(action_bar, text="Apply Window", command=self.apply_window_to_period, style="Secondary.TButton").pack(fill="x", pady=(8, 0))
        ttk.Button(action_bar, text="Jet Reference", command=self.plot_spectrogram, style="Secondary.TButton").pack(fill="x", pady=(8, 0))
        ttk.Button(action_bar, text="FFT-Gated Presence", command=self.plot_component_presence_chart, style="Secondary.TButton").pack(fill="x", pady=(8, 0))

    def _build_cross_correlation_controls(self, side: ttk.Frame) -> None:
        card = ttk.Frame(side, style="CardAlt.TFrame", padding=12)
        card.pack(fill="x", pady=(14, 0))
        ttk.Label(card, text="Cross-correlation", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(
            card,
            text="Take a segment from signal A and slide it across signal B to find matching delays.",
            style="CardBody.TLabel",
            wraplength=300,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 8))
        ttk.Label(card, text="Template signal A", style="CardBody.TLabel").grid(row=2, column=0, columnspan=2, sticky="w")
        self.cross_template_combo = ttk.Combobox(card, textvariable=self.cross_template_signal_var, state="readonly", width=28)
        self.cross_template_combo.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 8))
        ttk.Label(card, text="Search signal B", style="CardBody.TLabel").grid(row=4, column=0, columnspan=2, sticky="w")
        self.cross_search_combo = ttk.Combobox(card, textvariable=self.cross_search_signal_var, state="readonly", width=28)
        self.cross_search_combo.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(4, 8))
        for label, row, column in (
            ("Template start [s]", 6, 0),
            ("Template length [s]", 6, 1),
            ("Min corr.", 8, 0),
        ):
            ttk.Label(card, text=label, style="CardBody.TLabel").grid(row=row, column=column, sticky="w", pady=(6, 0), padx=(0, 8))
        ttk.Entry(card, textvariable=self.cross_template_start_var, width=12).grid(row=7, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(card, textvariable=self.cross_template_duration_var, width=12).grid(row=7, column=1, sticky="ew")
        ttk.Entry(card, textvariable=self.cross_min_correlation_var, width=12).grid(row=9, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(card, text="Use Selected As A", command=self.use_selected_as_cross_template, style="Secondary.TButton").grid(
            row=10,
            column=0,
            sticky="ew",
            padx=(0, 8),
            pady=(10, 0),
        )
        ttk.Button(card, text="Use Selected As B", command=self.use_selected_as_cross_search, style="Secondary.TButton").grid(
            row=10,
            column=1,
            sticky="ew",
            pady=(10, 0),
        )
        ttk.Button(card, text="Run Cross-Correlation", command=self.run_cross_correlation, style="Accent.TButton").grid(
            row=11,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(10, 0),
        )
        card.columnconfigure(0, weight=1)
        card.columnconfigure(1, weight=1)

    def _build_visible_results_strip(self, plot_zone: ttk.Frame) -> None:
        strip = ttk.Frame(plot_zone, style="CardAlt.TFrame", padding=(8, 5))
        strip.pack(fill="x", pady=(0, 6))
        ttk.Label(strip, text="Current Results", style="CardBody.TLabel").pack(side="left", padx=(0, 10))
        ttk.Label(strip, textvariable=self.result_summary_var, style="CardBody.TLabel", wraplength=780).pack(
            side="left",
            fill="x",
            expand=True,
        )
        ttk.Button(strip, text="Full Results", command=self.open_results_window, style="Secondary.TButton").pack(side="right", padx=(10, 0))

    def _build_results_panel(self, plot_zone: ttk.Frame) -> None:
        result_shell = ttk.Frame(plot_zone, style="Card.TFrame")
        result_shell.pack(fill="x", pady=(14, 0))
        ttk.Label(result_shell, text="Results", style="CardTitle.TLabel").pack(anchor="w")
        self.result_tree = ttk.Treeview(result_shell, columns=("metric", "value"), show="headings", height=4)
        self.result_tree.heading("metric", text="Metric")
        self.result_tree.heading("value", text="Value")
        self.result_tree.column("metric", width=130, stretch=False)
        self.result_tree.column("value", width=210, stretch=True)
        self.result_tree.pack(fill="x", pady=(6, 0))

    def refresh_library(self) -> None:
        historical = index_historical_tests(self.analysis_data_dir, self.analysis_output_dir)
        captures = index_saved_captures(self.analysis_output_dir / "captures", self.analysis_data_dir)
        generic = index_csv_signals(self.analysis_data_dir)
        existing_keys = {(signal.csv_path.resolve(), signal.column) for signal in historical + captures}
        generic = [signal for signal in generic if (signal.csv_path.resolve(), signal.column) not in existing_keys]
        self.library = historical + captures + generic
        self.listbox.delete(0, "end")
        for signal in self.library:
            self.listbox.insert("end", signal.label)
        self._refresh_cross_correlation_choices()
        if self.library:
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(0)
            self.listbox.activate(0)
            self.show_selected_signal()
            self.status_var.set(
                (
                    f"Indexed {len(historical)} historical signals, {len(captures)} saved VoltScope capture signals, "
                    f"and {len(generic)} generic CSV signals."
                )
            )
        else:
            self._show_empty_state()
            self._set_result_rows([("Library", "No signals were found in the library yet.")])
            self.status_var.set("No signals were found in the library yet.")

    def _refresh_cross_correlation_choices(self) -> None:
        labels = [signal.label for signal in self.library]
        if hasattr(self, "cross_template_combo"):
            self.cross_template_combo.configure(values=labels)
        if hasattr(self, "cross_search_combo"):
            self.cross_search_combo.configure(values=labels)
        if not labels:
            self.cross_template_signal_var.set("")
            self.cross_search_signal_var.set("")
            return
        if self.cross_template_signal_var.get() not in labels:
            self.cross_template_signal_var.set(labels[0])
        if self.cross_search_signal_var.get() not in labels:
            self.cross_search_signal_var.set(labels[1] if len(labels) > 1 else labels[0])

    def selected_signal(self) -> IndexedSignal | None:
        selection = self.listbox.curselection()
        if not selection:
            return None
        return self.library[selection[0]]

    def use_selected_as_cross_template(self) -> None:
        selected = self.selected_signal()
        if selected is not None:
            self.cross_template_signal_var.set(selected.label)

    def use_selected_as_cross_search(self) -> None:
        selected = self.selected_signal()
        if selected is not None:
            self.cross_search_signal_var.set(selected.label)

    def set_workspace(self, workspace: str) -> None:
        self.workspace_var.set(workspace)
        self.workspace_label_var.set(f"Workspace: {workspace}")
        self.render_current_workspace()

    def render_current_workspace(self) -> None:
        workspace = self.workspace_var.get()
        if workspace == WORKSPACE_FFT:
            self.plot_fft()
        elif workspace == WORKSPACE_SPECTROGRAM:
            self.plot_component_presence_chart()
        elif workspace == WORKSPACE_CROSS_CORRELATION:
            self.run_cross_correlation()
        else:
            self.plot_acceleration()

    def load_manual_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a CSV signal file",
            initialdir=str(DATA_DIR),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        self.manual_csv = Path(path)
        try:
            columns = pd.read_csv(self.manual_csv, nrows=0).columns.tolist()
        except Exception as exc:
            messagebox.showerror("Cannot read CSV", str(exc))
            self.manual_csv = None
            return
        time_candidates = [""] + [column for column in columns if "time" in column.lower()]
        if "time_s" in columns:
            self.manual_time_var.set("time_s")
        elif len(time_candidates) > 1:
            self.manual_time_var.set(time_candidates[1])
        else:
            self.manual_time_var.set("")
        signal_columns = [column for column in columns if column != self.manual_time_var.get()]
        self.manual_column_combo.configure(values=signal_columns)
        self.manual_time_combo.configure(values=[""] + columns)
        if signal_columns:
            self.manual_column_var.set(signal_columns[0])
        self.manual_info_var.set(f"Manual CSV loaded: {self.manual_csv}")
        self.latest_period_data = None
        self.plot_acceleration()
        self.status_var.set("Manual CSV loaded. Showing the selected signal in large format.")

    def clear_manual_csv(self) -> None:
        self.manual_csv = None
        self.manual_column_var.set("")
        self.manual_time_var.set("")
        self.manual_column_combo.configure(values=[])
        self.manual_time_combo.configure(values=[])
        self.manual_info_var.set("No manual CSV loaded.")
        self.latest_period_data = None
        if self.library:
            self.show_selected_signal()
            self.status_var.set("Manual CSV cleared. Showing the selected library signal again.")
        else:
            self._show_empty_state()
            self.status_var.set("Manual CSV cleared.")

    def load_manual_png(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a graph PNG file",
            initialdir=str(OUTPUT_DIR),
            filetypes=[
                ("Graph images", "*.png *.jpg *.jpeg *.bmp"),
                ("PNG files", "*.png"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.manual_png = Path(path)
        self.latest_period_data = None
        self.show_manual_png()

    def clear_manual_png(self) -> None:
        self.manual_png = None
        self.manual_png_info_var.set("No PNG graph loaded.")
        if self.library or self.manual_csv:
            self.render_current_workspace()
            self.status_var.set("Manual PNG cleared. Showing the active data signal again.")
        else:
            self._show_empty_state()
            self.status_var.set("Manual PNG cleared.")

    def show_manual_png(self) -> None:
        if self.manual_png is None:
            return
        try:
            image = mpimg.imread(self.manual_png)
        except Exception as exc:
            messagebox.showerror("Cannot read PNG graph", str(exc))
            self.manual_png = None
            self.manual_png_info_var.set("No PNG graph loaded.")
            return

        self.workspace_label_var.set("Workspace: PNG Graph Viewer")
        self._set_single_plot()
        self.primary_ax.imshow(image)
        self.primary_ax.axis("off")
        self.primary_ax.set_title(self.manual_png.name, pad=12)
        self.figure.suptitle(str(self.manual_png), fontsize=10)
        self.manual_png_info_var.set(f"PNG loaded: {self.manual_png}")
        self._set_result_rows(
            [
                ("Manual PNG graph", self.manual_png.name),
                ("Path", str(self.manual_png)),
                ("Mode", "Image display only; FFT, grading, and spectrogram require CSV data."),
            ]
        )
        self._draw_canvas()
        self.status_var.set("Manual PNG graph loaded. This viewer displays the image only; numerical analysis still uses CSV data.")

    def active_signal(self) -> tuple[np.ndarray, np.ndarray, float, str, str]:
        time_s, signal, sample_rate, label, unit = self.active_base_signal()
        if self.use_crop_var.get():
            return self._cropped_signal(time_s, signal, sample_rate, label, unit)
        return time_s, signal, sample_rate, label, unit

    def active_base_signal(self) -> tuple[np.ndarray, np.ndarray, float, str, str]:
        if self.manual_csv and self.manual_column_var.get().strip():
            return self._load_manual_signal()
        indexed = self.selected_signal()
        if indexed is None:
            raise ValueError("Select a signal from the library or load a manual CSV first.")
        return self._load_indexed_signal(indexed)

    def _cropped_signal(
        self,
        time_s: np.ndarray,
        signal: np.ndarray,
        sample_rate: float,
        label: str,
        unit: str,
    ) -> tuple[np.ndarray, np.ndarray, float, str, str]:
        start_s = self._numeric_field(self.crop_start_var, "Crop start A")
        end_s = self._numeric_field(self.crop_end_var, "Crop end B")
        if end_s <= start_s:
            raise ValueError("Crop end B must be greater than crop start A.")
        if len(time_s) < 2:
            raise ValueError("The selected signal is too short to crop.")
        available_start = float(np.nanmin(time_s))
        available_end = float(np.nanmax(time_s))
        if end_s < available_start or start_s > available_end:
            raise ValueError(
                f"Crop interval does not overlap the signal time range: {available_start:.8g} s to {available_end:.8g} s."
            )
        start_s = max(start_s, available_start)
        end_s = min(end_s, available_end)
        mask = (time_s >= start_s) & (time_s <= end_s)
        if np.count_nonzero(mask) < 2:
            raise ValueError("Crop interval contains fewer than two samples.")
        cropped_time = time_s[mask]
        cropped_signal = signal[mask]
        cropped_label = f"{label} | crop {start_s:g}-{end_s:g} s"
        return cropped_time, cropped_signal, sample_rate, cropped_label, unit

    def crop_and_show_signal(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_base_signal()
            cropped_time, cropped_signal, _sample_rate, cropped_label, _unit = self._cropped_signal(
                time_s,
                signal,
                sample_rate,
                label,
                unit,
            )
        except Exception as exc:
            self.use_crop_var.set(False)
            messagebox.showerror("Cannot crop signal", str(exc))
            return
        self.use_crop_var.set(True)
        self.latest_period_data = None
        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        self._set_single_plot()
        self._draw_signal_axis(self.primary_ax, cropped_time, cropped_signal, cropped_label, unit, title="Cropped Time-Variant Signal")
        self.figure.suptitle(
            (
                f"Crop: {cropped_time[0]:.8g} to {cropped_time[-1]:.8g} s | "
                f"Duration: {cropped_time[-1] - cropped_time[0]:.8g} s | Samples: {len(cropped_signal)}"
            ),
            fontsize=11,
        )
        self._set_result_rows(
            [
                ("Workspace", WORKSPACE_TIME),
                ("Signal", label),
                ("Crop start A", f"{cropped_time[0]:.8g} s"),
                ("Crop end B", f"{cropped_time[-1]:.8g} s"),
                ("Crop duration", f"{cropped_time[-1] - cropped_time[0]:.8g} s"),
                ("Crop samples", str(len(cropped_signal))),
                ("Crop analysis", "Enabled"),
            ]
        )
        self.crop_info_var.set(
            f"Using crop {cropped_time[0]:.5g}-{cropped_time[-1]:.5g} s ({len(cropped_signal)} samples) for analysis."
        )
        self._draw_canvas()
        self.status_var.set(f"Showing cropped signal for {label}. Analysis actions now use the crop.")

    def export_crop_to_folder(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_base_signal()
            cropped_time, cropped_signal, _sample_rate, cropped_label, _unit = self._cropped_signal(
                time_s,
                signal,
                sample_rate,
                label,
                unit,
            )
        except Exception as exc:
            messagebox.showerror("Cannot export crop", str(exc))
            return

        try:
            self.crop_export_dir.mkdir(parents=True, exist_ok=True)
            start_s = float(cropped_time[0])
            end_s = float(cropped_time[-1])
            signal_slug = slugify(label, "signal")
            prefix = f"{timestamp_id()}_{signal_slug}_crop_{slugify(f'{start_s:g}_{end_s:g}', 'range')}"
            csv_path = self.crop_export_dir / f"{prefix}.csv"
            graph_path = self.crop_export_dir / f"{prefix}.png"
            fft_graph_path = self.crop_export_dir / f"{prefix}_fft_0_5000Hz.png"
            view_path = self.crop_export_dir / f"{prefix}_app_view.png"
            metadata_path = self.crop_export_dir / f"{prefix}_metadata.txt"

            value_column = slugify(f"{label}_{unit}", "value")
            frame = pd.DataFrame(
                {
                    "time_s": cropped_time,
                    "local_time_s": cropped_time - cropped_time[0],
                    value_column: cropped_signal,
                }
            )
            frame.to_csv(csv_path, index=False)

            export_figure = Figure(figsize=(13.5, 6.8), dpi=160, constrained_layout=True)
            axis = export_figure.add_subplot(111)
            axis.plot(cropped_time, cropped_signal, linewidth=1.0, color="#5e8ca7")
            axis.set_title(f"Cropped Signal: {label}")
            axis.set_xlabel("Time [s]")
            axis.set_ylabel(f"Amplitude [{unit}]")
            axis.grid(True, alpha=0.30)
            export_figure.savefig(graph_path, dpi=160, bbox_inches="tight")

            crop_stats = self._export_crop_fft_summary(
                cropped_signal,
                sample_rate,
                unit,
                label,
                fft_graph_path,
            )

            metadata_path.write_text(
                "\n".join(
                    [
                        "VoltScope Studio crop export",
                        f"Signal: {label}",
                        f"Unit: {unit}",
                        f"Source CSV: {self._active_source_path()}",
                        f"Crop start: {start_s:.12g} s",
                        f"Crop end: {end_s:.12g} s",
                        f"Crop duration: {end_s - start_s:.12g} s",
                        f"Samples: {len(cropped_signal)}",
                        f"Sample rate: {sample_rate:.12g} Hz",
                        "",
                        "Crop statistics",
                        f"RMS: {crop_stats['rms']:.12g} {unit}",
                        f"Maximum: {crop_stats['maximum']:.12g} {unit}",
                        f"Minimum: {crop_stats['minimum']:.12g} {unit}",
                        "",
                        "FFT summary",
                        "FFT method: Hann-windowed single-sided FFT of crop after DC removal",
                        f"FFT displayed frequency range: 0 to {crop_stats['fft_limit_hz']:.12g} Hz",
                        f"FFT graph: {fft_graph_path}",
                        *[
                            (
                                f"FFT peak {idx}: frequency={peak['frequency_hz']:.12g} Hz, "
                                f"amplitude={peak['amplitude']:.12g} {unit}"
                            )
                            for idx, peak in enumerate(crop_stats["top_fft_peaks"], start=1)
                        ],
                        "",
                        f"Cropped CSV: {csv_path}",
                        f"Cropped graph: {graph_path}",
                        f"FFT graph: {fft_graph_path}",
                    ]
                ),
                encoding="utf-8",
            )

            self.use_crop_var.set(True)
            self.latest_period_data = None
            self.workspace_var.set(WORKSPACE_TIME)
            self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
            self._set_single_plot()
            self._draw_signal_axis(self.primary_ax, cropped_time, cropped_signal, cropped_label, unit, title="Exported Cropped Time-Variant Signal")
            self.figure.suptitle(
                (
                    f"Exported crop: {cropped_time[0]:.8g} to {cropped_time[-1]:.8g} s | "
                    f"Duration: {cropped_time[-1] - cropped_time[0]:.8g} s | Saved to {self.crop_export_dir}"
                ),
                fontsize=11,
            )
            self.figure.savefig(view_path, dpi=180, bbox_inches="tight")
            self._set_result_rows(
                [
                    ("Export folder", str(self.crop_export_dir)),
                    ("Cropped CSV", str(csv_path)),
                    ("Cropped graph", str(graph_path)),
                    ("FFT graph 0-5000 Hz", str(fft_graph_path)),
                    ("App view image", str(view_path)),
                    ("Crop RMS", f"{crop_stats['rms']:.8g} {unit}"),
                    ("Crop maximum", f"{crop_stats['maximum']:.8g} {unit}"),
                    ("Crop minimum", f"{crop_stats['minimum']:.8g} {unit}"),
                    ("Crop start A", f"{cropped_time[0]:.8g} s"),
                    ("Crop end B", f"{cropped_time[-1]:.8g} s"),
                    ("Crop samples", str(len(cropped_signal))),
                    *[
                        (
                            f"FFT peak {idx}",
                            f"{peak['frequency_hz']:.8g} Hz, amplitude={peak['amplitude']:.8g} {unit}",
                        )
                        for idx, peak in enumerate(crop_stats["top_fft_peaks"], start=1)
                    ],
                ]
            )
            self.crop_info_var.set(
                f"Exported crop {cropped_time[0]:.5g}-{cropped_time[-1]:.5g} s to {self.crop_export_dir}."
            )
            self._draw_canvas()
            self.status_var.set(f"Crop exported: {csv_path}")
            messagebox.showinfo("Crop exported", f"Saved cropped CSV and graph to:\n{self.crop_export_dir}")
        except Exception as exc:
            messagebox.showerror("Cannot export crop", str(exc))

    def _export_crop_fft_summary(
        self,
        cropped_signal: np.ndarray,
        sample_rate: float,
        unit: str,
        label: str,
        fft_graph_path: Path,
    ) -> dict[str, object]:
        values = np.asarray(cropped_signal, dtype=float)
        rms = float(np.sqrt(np.mean(values**2)))
        maximum = float(np.max(values))
        minimum = float(np.min(values))
        centered = values - np.mean(values)
        freqs, amplitude = compute_fft(centered, sample_rate)
        fft_limit_hz = float(min(5000.0, sample_rate / 2.0))
        mask = (freqs >= 0.0) & (freqs <= fft_limit_hz)
        peak_mask = (freqs > 0.0) & (freqs <= fft_limit_hz)
        peak_source = np.flatnonzero(peak_mask)
        local_peaks, _props = find_peaks(amplitude[peak_mask])
        if local_peaks.size:
            candidate_indices = peak_source[local_peaks]
        else:
            candidate_indices = peak_source
        if candidate_indices.size:
            amplitude_floor = max(float(np.max(amplitude[candidate_indices])) * 1e-6, np.finfo(float).eps)
            candidate_indices = candidate_indices[amplitude[candidate_indices] > amplitude_floor]
        if candidate_indices.size:
            top_indices = candidate_indices[np.argsort(amplitude[candidate_indices])[::-1][:3]]
        else:
            top_indices = np.asarray([], dtype=int)
        top_fft_peaks = [
            {
                "frequency_hz": float(freqs[index]),
                "amplitude": float(amplitude[index]),
            }
            for index in top_indices
        ]

        fft_figure = Figure(figsize=(13.5, 6.8), dpi=160, constrained_layout=True)
        axis = fft_figure.add_subplot(111)
        axis.plot(freqs[mask], amplitude[mask], linewidth=1.0, color="#f0a53a")
        for idx, peak in enumerate(top_fft_peaks, start=1):
            axis.scatter([peak["frequency_hz"]], [peak["amplitude"]], color="#f05d5e", s=32, zorder=5)
            axis.annotate(
                str(idx),
                (peak["frequency_hz"], peak["amplitude"]),
                textcoords="offset points",
                xytext=(6, 7),
                fontsize=9,
                color="#f05d5e",
            )
        axis.set_title(f"Cropped Segment FFT 0-{fft_limit_hz:g} Hz: {label}")
        axis.set_xlabel("Frequency [Hz]")
        axis.set_ylabel(f"Amplitude [{unit}]")
        axis.set_xlim(0.0, fft_limit_hz)
        axis.grid(True, alpha=0.30)
        fft_figure.savefig(fft_graph_path, dpi=160, bbox_inches="tight")

        return {
            "rms": rms,
            "maximum": maximum,
            "minimum": minimum,
            "fft_limit_hz": fft_limit_hz,
            "top_fft_peaks": top_fft_peaks,
        }

    def toggle_crop_scope(self) -> None:
        if self.use_crop_var.get():
            self.crop_and_show_signal()
            return
        self.clear_crop()

    def clear_crop(self) -> None:
        self.use_crop_var.set(False)
        self.latest_period_data = None
        self.crop_info_var.set("FULL SIGNAL ACTIVE. Enter A/B seconds and press Crop And Show to analyze only that range.")
        try:
            self.render_current_workspace()
        except Exception:
            self._show_empty_state()
        self.status_var.set("Crop disabled. Analysis actions use the full selected signal again.")

    def _active_source_path(self) -> str:
        if self.manual_csv is not None:
            return str(self.manual_csv)
        selected = self.selected_signal()
        return str(selected.csv_path) if selected is not None else ""

    def identify_crop_peaks(self) -> None:
        self.use_crop_var.set(True)
        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        self.identify_peaks()

    def identify_crop_window_peaks(self) -> None:
        self.use_crop_var.set(True)
        try:
            time_s, signal, _sample_rate, label, unit = self.active_signal()
            peaks, props = self._window_detect_time_peaks(time_s, signal)
        except Exception as exc:
            messagebox.showerror("Cannot identify crop window peaks", str(exc))
            return
        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        self._set_single_plot()
        self._draw_signal_axis(self.primary_ax, time_s, signal, label, unit, title="Cropped Signal With Window-Detected Peaks")
        self._annotate_peaks(self.primary_ax, time_s, signal, peaks)
        rows = [
            ("Detected crop window peaks", str(len(peaks))),
            ("Window detector", self._format_window_detector(props)),
        ]
        rows.extend((f"Peak {idx + 1}", f"time={time_s[p]:.8g} s, amplitude={signal[p]:.8g} {unit}") for idx, p in enumerate(peaks))
        self._set_result_rows(rows)
        self.crop_info_var.set(f"Using crop for analysis. Window detector accepted {len(peaks)} peaks.")
        self._draw_canvas()
        self.status_var.set(f"Window-detected {len(peaks)} peaks on cropped signal for {label}.")

    def autocorrelation_on_crop(self) -> None:
        self.use_crop_var.set(True)
        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        self.compute_autocorrelation_period()

    def _load_manual_signal(self) -> tuple[np.ndarray, np.ndarray, float, str, str]:
        if self.manual_csv is None:
            raise ValueError("No manual CSV is loaded.")
        column = self.manual_column_var.get().strip()
        time_column = self.manual_time_var.get().strip()
        if not column:
            raise ValueError("Select a manual signal column first.")
        usecols = [column]
        if time_column:
            usecols.append(time_column)
        df = pd.read_csv(self.manual_csv, usecols=usecols)
        if time_column:
            time_s = df[time_column].to_numpy(dtype=float)
            if len(time_s) < 2:
                raise ValueError("The selected time column does not have enough samples.")
            sample_rate = 1.0 / (time_s[1] - time_s[0])
        else:
            sample_rate = float(self.manual_sample_rate_var.get())
            if sample_rate <= 0:
                raise ValueError("Fallback sample rate must be greater than zero.")
            time_s = np.arange(len(df), dtype=float) / sample_rate
        scale = float(self.manual_scale_var.get())
        offset = float(self.manual_offset_var.get())
        unit = self.manual_unit_var.get().strip() or "V"
        signal = df[column].to_numpy(dtype=float) * scale + offset
        label = f"{self.manual_csv.stem} - {column}"
        return time_s, signal, sample_rate, label, unit

    def _load_indexed_signal(self, indexed: IndexedSignal) -> tuple[np.ndarray, np.ndarray, float, str, str]:
        usecols = [indexed.column]
        if indexed.time_column:
            usecols.append(indexed.time_column)
        df = pd.read_csv(indexed.csv_path, usecols=list(dict.fromkeys(usecols)))
        if indexed.time_column:
            time_s = df[indexed.time_column].to_numpy(dtype=float)
        else:
            sample_rate = float(self.manual_sample_rate_var.get() or "51200")
            if sample_rate <= 0:
                raise ValueError("Fallback sample rate must be greater than zero.")
            time_s = np.arange(len(df), dtype=float) / sample_rate
        signal = df[indexed.column].to_numpy(dtype=float)
        sample_rate = 1.0 / (time_s[1] - time_s[0]) if len(time_s) > 1 else 51200.0
        return time_s, signal, sample_rate, indexed.label, indexed.unit

    def _load_library_signal_by_label(self, label: str) -> tuple[np.ndarray, np.ndarray, float, str, str]:
        for signal in self.library:
            if signal.label == label:
                return self._load_indexed_signal(signal)
        raise ValueError(f"Signal not found in library: {label}")

    def show_selected_signal(self) -> None:
        self.latest_period_data = None
        try:
            self.render_current_workspace()
        except Exception as exc:
            messagebox.showerror("Cannot show signal", str(exc))

    def plot_acceleration(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_signal()
        except Exception as exc:
            messagebox.showerror("Cannot plot signal", str(exc))
            return
        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        self._set_single_plot()
        self._draw_signal_axis(self.primary_ax, time_s, signal, label, unit)
        self.figure.suptitle(
            f"Samples: {len(signal)} | Sample rate: {sample_rate:.2f} Hz | Min / Max: {np.min(signal):.4g} / {np.max(signal):.4g}",
            fontsize=11,
        )
        self._draw_canvas()
        self._set_result_rows([("Workspace", WORKSPACE_TIME), ("Signal", label), ("Samples", str(len(signal)))])
        self.status_var.set(f"Showing acceleration signal for {label}.")

    def compute_signal_grading(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_signal()
        except Exception as exc:
            messagebox.showerror("Cannot grade signal", str(exc))
            return
        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        self._set_single_plot()
        self._draw_signal_axis(self.primary_ax, time_s, signal, label, unit)
        rms = float(np.sqrt(np.mean(signal**2)))
        crest = float(np.max(np.abs(signal)) / rms) if rms else float("nan")
        rows = [
            ("Signal", label),
            ("Mean", f"{np.mean(signal):.8g} {unit}"),
            ("Variance", f"{np.var(signal):.8g} {unit}^2"),
            ("Kurtosis (Pearson)", f"{kurtosis(signal, fisher=False, bias=False):.8g}"),
            ("Root mean square", f"{rms:.8g} {unit}"),
            ("Skewness", f"{skew(signal, bias=False):.8g}"),
            ("Crest factor", f"{crest:.8g}"),
        ]
        self._set_result_rows(rows)
        self._draw_canvas()
        self.status_var.set(f"Signal grading complete for {label}.")

    def compute_autocorrelation_period(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_signal()
            autocorr, delays, autocorr_info = self._period_correlation(signal, sample_rate)
            peak_indices, peak_props = self._autocorrelation_peaks(
                autocorr,
                sample_rate,
                min_delay_s=float(autocorr_info["min_peak_delay_s"]),
            )
            period_hint = None if autocorr_info["mode"] == "template" else self._dominant_period_hint(signal, sample_rate)
            period_result = self._estimate_period(delays, autocorr, peak_indices, period_hint)
            period_data = self._isolate_period(time_s, signal, sample_rate, period_result)
        except Exception as exc:
            messagebox.showerror("Cannot compute autocorrelation", str(exc))
            return

        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        axes = self._set_multi_plots(3, shared_time=False, height_ratios=[1.0, 1.0, 1.0])
        self._draw_signal_axis(axes[0], time_s, signal, label, unit, title="Original Time-Variant Signal")
        axes[1].plot(delays, autocorr, linewidth=1.0, color="#f0a53a")
        if len(peak_indices):
            shown = peak_indices[: min(40, len(peak_indices))]
            axes[1].scatter(delays[shown], autocorr[shown], color="#f05d5e", s=18, zorder=4)
        if period_result["period_s"] is not None:
            axes[1].axvline(
                float(period_result["period_s"]),
                color="#ecf4ff",
                linestyle="--",
                linewidth=1.0,
                alpha=0.9,
                label=f"estimated period {float(period_result['period_s']):.5g} s",
            )
            axes[1].legend(loc="upper right", fontsize=8)
        axes[1].set_title(str(autocorr_info["title"]))
        axes[1].set_xlabel("Delay [s]")
        axes[1].set_ylabel("Correlation")
        axes[1].grid(True, alpha=0.28)

        if period_data:
            period_time = period_data["time_s"]
            period_signal = period_data["signal"]
            axes[2].plot(period_time, period_signal, linewidth=1.0, color="#5e8ca7")
            axes[2].set_title(f"Isolated One Period ({period_result['period_s']:.8g} s)")
            axes[2].set_xlabel("Local time [s]")
            axes[2].set_ylabel(f"Amplitude [{unit}]")
            axes[2].grid(True, alpha=0.28)
            self.latest_period_data = {
                **period_data,
                "label": label,
                "unit": unit,
                "sample_rate": sample_rate,
                "period_s": period_result["period_s"],
            }
        else:
            axes[2].axis("off")
            axes[2].text(
                0.5,
                0.5,
                "No period could be isolated.",
                ha="center",
                va="center",
                fontsize=13,
                color="#e9f1f6",
                transform=axes[2].transAxes,
            )
            self.latest_period_data = None

        rows = [
            ("Correlation method", str(autocorr_info["description"])),
            ("Autocorrelation peaks", str(len(peak_indices))),
            ("Peak detection prominence", self._format_peak_prominence(peak_props)),
            ("Period status", period_result["status"]),
        ]
        if period_result["period_s"] is not None:
            rows.extend(
                [
                    ("Estimated period", f"{period_result['period_s']:.8g} s"),
                    ("Estimated frequency", f"{1.0 / period_result['period_s']:.8g} Hz"),
                    ("Cleaned peak distances", str(period_result["cleaned_distance_count"])),
                    ("Matched autocorr peaks", str(period_result.get("matched_peak_count", ""))),
                    ("Period consistency", f"{period_result.get('period_consistency', float('nan')):.4g}"),
                ]
            )
        self._set_result_rows(rows)
        self._draw_canvas()
        self.status_var.set(f"Autocorrelation complete for {label}: {period_result['status']}")

    def apply_window_to_period(self) -> None:
        if self.latest_period_data is None:
            self.compute_autocorrelation_period()
        if self.latest_period_data is None:
            self.status_var.set("No period is available for windowing.")
            return
        period_time = np.asarray(self.latest_period_data["time_s"], dtype=float)
        raw = np.asarray(self.latest_period_data["signal"], dtype=float)
        unit = str(self.latest_period_data["unit"])
        label = str(self.latest_period_data["label"])
        window, window_label = self._window_values(len(raw))
        windowed = raw * window

        axes = self._set_multi_plots(3, shared_time=True, height_ratios=[1.0, 1.0, 1.0])
        axes[0].plot(period_time, raw, linewidth=1.0, color="#5e8ca7")
        axes[0].set_title(f"Raw Isolated Period: {label}")
        axes[0].set_ylabel(f"Amplitude [{unit}]")
        axes[0].grid(True, alpha=0.28)
        axes[1].plot(period_time, window, linewidth=1.0, color="#f0a53a")
        axes[1].set_title(f"Window Shape: {window_label}")
        axes[1].set_ylabel("Weight")
        axes[1].grid(True, alpha=0.28)
        axes[2].plot(period_time, windowed, linewidth=1.0, color="#f05d5e")
        axes[2].set_title("Windowed One-Period Signal")
        axes[2].set_xlabel("Local time [s]")
        axes[2].set_ylabel(f"Amplitude [{unit}]")
        axes[2].grid(True, alpha=0.28)
        self._set_result_rows(
            [
                ("Window", window_label),
                ("Period", f"{float(self.latest_period_data['period_s']):.8g} s"),
                ("Samples in period", str(len(raw))),
                ("Windowed RMS", f"{np.sqrt(np.mean(windowed**2)):.8g} {unit}"),
            ]
        )
        self._draw_canvas()
        self.status_var.set(f"Applied {window_label} window to one period of {label}.")

    def run_cross_correlation(self) -> None:
        try:
            template_label = self.cross_template_signal_var.get().strip()
            search_label = self.cross_search_signal_var.get().strip()
            if not template_label or not search_label:
                raise ValueError("Select both a template signal A and a search signal B.")
            template_time, template_raw, template_rate, template_label, template_unit = self._load_library_signal_by_label(template_label)
            search_time, search_raw, search_rate, search_label, search_unit = self._load_library_signal_by_label(search_label)
            template_processed, template_processing = self._processed_signal(template_raw, template_rate)
            search_processed, search_processing = self._processed_signal(search_raw, search_rate)
            search_time, search_processed = self._resample_to_rate(search_time, search_processed, search_rate, template_rate)
            template_start = self._numeric_field(self.cross_template_start_var, "Template start")
            requested_duration = self._numeric_field(self.cross_template_duration_var, "Template length")
            if requested_duration <= 0:
                raise ValueError("Template length must be greater than zero.")
            min_correlation = self._numeric_field(self.cross_min_correlation_var, "Minimum correlation")
            if min_correlation < -1.0 or min_correlation > 1.0:
                raise ValueError("Minimum correlation must be between -1 and 1.")
            segment_time, segment_signal, actual_start, actual_duration = self._extract_template_segment(
                template_time,
                template_processed,
                template_rate,
                template_start,
                requested_duration,
            )
            correlation, search_starts, delays = self._normalized_template_cross_correlation(
                segment_signal,
                search_processed,
                template_rate,
                float(search_time[0]),
                actual_start,
            )
            peaks, peak_props = self._cross_correlation_peaks(correlation, template_rate, min_correlation)
        except Exception as exc:
            messagebox.showerror("Cannot compute cross-correlation", str(exc))
            return

        self.workspace_var.set(WORKSPACE_CROSS_CORRELATION)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_CROSS_CORRELATION}")
        axes = self._set_multi_plots(3, shared_time=False, height_ratios=[1.0, 1.0, 1.0])
        local_template_time = segment_time - segment_time[0]
        self._plot_limited_line(axes[0], local_template_time, segment_signal, color="#f0a53a")
        axes[0].set_title(f"Template A: {template_label} ({actual_start:.5g}-{actual_start + actual_duration:.5g} s)")
        axes[0].set_xlabel("Template local time [s]")
        axes[0].set_ylabel(f"Amplitude [{template_unit}]")
        axes[0].grid(True, alpha=0.28)

        self._plot_limited_line(axes[1], search_time, search_processed, color="#5e8ca7")
        shown_peaks = peaks[: min(10, len(peaks))]
        for peak_idx in shown_peaks:
            start = float(search_starts[peak_idx])
            axes[1].axvspan(start, start + actual_duration, color="#f0a53a", alpha=0.18)
            axes[1].axvline(start, color="#f05d5e", linewidth=0.9, alpha=0.85)
        axes[1].set_title(f"Search Signal B: {search_label} (matched windows marked)")
        axes[1].set_xlabel("Search signal time [s]")
        axes[1].set_ylabel(f"Amplitude [{search_unit}]")
        axes[1].grid(True, alpha=0.28)

        self._plot_limited_line(axes[2], delays, correlation, color="#f0a53a")
        axes[2].axhline(min_correlation, color="#f05d5e", linestyle="--", linewidth=1.0, alpha=0.9)
        self._annotate_peaks(axes[2], delays, correlation, peaks)
        axes[2].set_title("Normalized Cross-Correlation: Template A Sliding Across Signal B")
        axes[2].set_xlabel("Delay = search-window start minus template start [s]")
        axes[2].set_ylabel("Correlation [-1 to 1]")
        axes[2].set_ylim(max(-1.05, float(np.nanmin(correlation)) - 0.05), min(1.05, float(np.nanmax(correlation)) + 0.05))
        axes[2].grid(True, alpha=0.28)

        rows = [
            ("Workspace", WORKSPACE_CROSS_CORRELATION),
            ("Template signal A", template_label),
            ("Search signal B", search_label),
            ("Requested template length", f"{requested_duration:.8g} s"),
            ("Actual template length", f"{actual_duration:.8g} s"),
            ("Template interval", f"{actual_start:.8g}-{actual_start + actual_duration:.8g} s"),
            ("Correlation sample rate", f"{template_rate:.8g} Hz"),
            ("Preprocessing A", template_processing),
            ("Preprocessing B", search_processing),
            ("Minimum correlation", f"{min_correlation:.8g}"),
            ("Detected cross-corr peaks", str(len(peaks))),
            ("Peak detection", self._format_peak_prominence(peak_props)),
        ]
        for idx, peak_idx in enumerate(peaks[: max(1, int(float(self.peak_count_var.get() or "10")))], start=1):
            rows.append(
                (
                    f"Peak {idx}",
                    (
                        f"delay={delays[peak_idx]:.8g} s, "
                        f"search start={search_starts[peak_idx]:.8g} s, "
                        f"corr={correlation[peak_idx]:.6g}"
                    ),
                )
            )
        self._set_result_rows(rows)
        self._draw_canvas()
        self.status_var.set(f"Cross-correlation complete: {len(peaks)} peak(s) found between A and B.")

    def identify_peaks(self) -> None:
        workspace = self.workspace_var.get()
        try:
            time_s, signal, sample_rate, label, unit = self.active_signal()
            if workspace == WORKSPACE_FFT:
                self._identify_fft_peaks(signal, sample_rate, label, unit)
            elif workspace == WORKSPACE_SPECTROGRAM:
                self._identify_spectrogram_bands(signal, sample_rate, label, unit)
            else:
                self._identify_time_peaks(time_s, signal, label, unit)
        except Exception as exc:
            messagebox.showerror("Cannot identify peaks", str(exc))

    def _identify_time_peaks(self, time_s: np.ndarray, signal: np.ndarray, label: str, unit: str) -> None:
        peaks, _props = self._top_peaks(signal)
        self.workspace_var.set(WORKSPACE_TIME)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_TIME}")
        self._set_single_plot()
        self._draw_signal_axis(self.primary_ax, time_s, signal, label, unit)
        self._annotate_peaks(self.primary_ax, time_s, signal, peaks)
        rows = [("Detected time peaks", str(len(peaks)))]
        rows.extend((f"Peak {idx + 1}", f"time={time_s[p]:.8g} s, amplitude={signal[p]:.8g} {unit}") for idx, p in enumerate(peaks))
        self._set_result_rows(rows)
        self._draw_canvas()
        self.status_var.set(f"Annotated {len(peaks)} time-domain peaks for {label}.")

    def _identify_fft_peaks(self, signal: np.ndarray, sample_rate: float, label: str, unit: str) -> None:
        processed, processing_label = self._processed_signal(signal, sample_rate)
        freqs, amplitude = compute_fft(processed, sample_rate)
        time_s = np.arange(len(processed), dtype=float) / sample_rate
        max_frequency = self._max_frequency(sample_rate)
        mask = (freqs > 0) & (freqs <= max_frequency)
        local_peaks, _props = self._top_peaks(amplitude[mask])
        source_indices = np.flatnonzero(mask)[local_peaks]
        self.workspace_var.set(WORKSPACE_FFT)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_FFT}")
        axes = self._set_multi_plots(2, shared_time=False, height_ratios=[1.0, 1.0])
        self._draw_signal_axis(axes[0], time_s, processed, label, unit, title=f"Processed Signal Used For FFT ({processing_label})")
        axes[1].plot(freqs, amplitude, linewidth=1.0, color="#f0a53a")
        axes[1].set_xlim(0, max_frequency)
        axes[1].set_title("FFT with Peaks")
        axes[1].set_xlabel("Frequency [Hz]")
        axes[1].set_ylabel(f"Amplitude [{unit}]")
        axes[1].grid(True, alpha=0.28)
        self._annotate_peaks(axes[1], freqs, amplitude, source_indices)
        rows = [("Detected FFT peaks", str(len(source_indices)))]
        rows.extend(
            (f"Peak {idx + 1}", f"frequency={freqs[p]:.8g} Hz, amplitude={amplitude[p]:.8g} {unit}")
            for idx, p in enumerate(source_indices)
        )
        self._set_result_rows(rows)
        self._draw_canvas()
        self.status_var.set(f"Annotated {len(source_indices)} FFT peaks for {label}.")

    def _identify_spectrogram_bands(self, signal: np.ndarray, sample_rate: float, label: str, unit: str) -> None:
        processed, processing_label = self._processed_signal(signal, sample_rate)
        freqs, amplitude = compute_fft(processed, sample_rate)
        max_frequency = self._max_frequency(sample_rate)
        bands = self._select_component_bands(freqs, amplitude, max_frequency)
        if not bands:
            self.plot_component_presence_chart()
            self._set_result_rows([("Detected bands", "No FFT components pass the current amplitude gate.")])
            return
        times, band_rows = self._compute_component_presence(processed, sample_rate, bands, max_frequency)
        threshold, threshold_source = self._resolve_presence_threshold(np.vstack([row["presence"] for row in band_rows]))
        self.workspace_var.set(WORKSPACE_SPECTROGRAM)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_SPECTROGRAM}")
        axes = self._set_multi_plots(2, shared_time=True, height_ratios=[1.0, 1.0])
        time_s = np.arange(len(signal), dtype=float) / sample_rate
        self._draw_signal_axis(
            axes[0],
            time_s,
            processed,
            label,
            unit,
            title=f"Processed Signal Used For Component Presence ({processing_label})",
            hide_x_labels=True,
        )
        self.secondary_ax = axes[1]
        self._draw_component_presence_axes(times, band_rows, threshold)
        axes[1].set_ylim(0, max_frequency)
        axes[1].set_title(f"FFT-Gated Component Bands ({processing_label})")
        axes[1].set_xlabel("Time [s]")
        axes[1].set_ylabel("Frequency [Hz]")
        rows = [("Detected bands", str(len(bands))), ("Presence threshold", f"{threshold:.4g} {threshold_source}")]
        rows.extend(
            (
                f"Band {idx + 1}",
                f"{band['low']:.5g}-{band['high']:.5g} Hz, center={band['center']:.5g} Hz, FFT peak={band['peak_fft']:.5g} {unit}",
            )
            for idx, band in enumerate(bands)
        )
        self._set_result_rows(rows)
        self._draw_canvas()
        self.status_var.set(f"Identified {len(bands)} FFT-gated frequency bands for {label}.")

    def plot_fft(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_signal()
            processed, processing_label = self._processed_signal(signal, sample_rate)
            freqs, amplitude = compute_fft(processed, sample_rate)
            max_frequency = self._max_frequency(sample_rate)
            bands = self._select_component_bands(freqs, amplitude, max_frequency)
        except Exception as exc:
            messagebox.showerror("Cannot compute FFT", str(exc))
            return
        self.workspace_var.set(WORKSPACE_FFT)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_FFT}")
        axes = self._set_multi_plots(2, shared_time=False, height_ratios=[1.0, 1.0])
        self._draw_signal_axis(axes[0], time_s, processed, label, unit, title=f"Processed Signal Used For FFT ({processing_label})")
        axes[1].plot(freqs, amplitude, linewidth=1.0, color="#f0a53a")
        gate = self._numeric_field(self.fft_amplitude_gate_var, "FFT amplitude gate")
        axes[1].axhline(gate, color="#f05d5e", linestyle="--", linewidth=1.0, alpha=0.9)
        for band in bands:
            axes[1].axvspan(band["low"], band["high"], color="#e3c16f", alpha=0.22)
        axes[1].set_xlim(0, max_frequency)
        axes[1].set_title("FFT")
        axes[1].set_xlabel("Frequency [Hz]")
        axes[1].set_ylabel(f"Amplitude [{unit}]")
        axes[1].grid(True, alpha=0.28)
        self._draw_canvas()
        self._set_result_rows(
            [
                ("Workspace", WORKSPACE_FFT),
                ("Signal", label),
                ("Max displayed frequency", f"{max_frequency:g} Hz"),
                ("FFT amplitude gate", f"{gate:g} {unit}"),
                ("FFT-gated bands", str(len(bands))),
            ]
        )
        self.status_var.set(f"Showing FFT for {label}.")

    def plot_spectrogram(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_signal()
            processed, processing_label = self._processed_signal(signal, sample_rate)
            extent, presence, reference_db, mode_label = self._compute_spectrogram_presence(processed, sample_rate)
        except Exception as exc:
            messagebox.showerror("Cannot compute spectrogram", str(exc))
            return
        self.workspace_var.set(WORKSPACE_SPECTROGRAM)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_SPECTROGRAM}")
        axes = self._set_multi_plots(2, shared_time=True, height_ratios=[1.0, 1.0])
        self._draw_signal_axis(axes[0], time_s, processed, label, unit, title=f"Processed Signal Used For Spectrogram ({processing_label})", hide_x_labels=True)
        image = axes[1].imshow(
            presence,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap="jet",
            vmin=0.0,
            vmax=1.0,
            interpolation="bilinear",
        )
        axes[1].set_title(f"Jet Reference Spectrogram ({mode_label}, reference {reference_db:.2f} dB, {processing_label})")
        axes[1].set_xlabel("Time [s]")
        axes[1].set_ylabel("Frequency [Hz]")
        self.figure.colorbar(image, ax=axes[1], label="Presence quotient [0-1]", pad=0.015)
        self.secondary_ax = axes[1]
        self._draw_canvas()
        self._set_result_rows(
            [
                ("Workspace", WORKSPACE_SPECTROGRAM),
                ("View", "Jet reference spectrogram"),
                ("Signal", label),
                ("Scale", mode_label),
                ("Reference", f"{reference_db:.4g} dB"),
            ]
        )
        self.status_var.set(f"Showing jet reference spectrogram for {label}.")

    def plot_component_presence_chart(self) -> None:
        try:
            time_s, signal, sample_rate, label, unit = self.active_signal()
            processed, processing_label = self._processed_signal(signal, sample_rate)
            freqs, amplitude = compute_fft(processed, sample_rate)
            max_frequency = self._max_frequency(sample_rate)
            bands = self._select_component_bands(freqs, amplitude, max_frequency)
            if not bands:
                self.workspace_var.set(WORKSPACE_SPECTROGRAM)
                self.workspace_label_var.set(f"Workspace: {WORKSPACE_SPECTROGRAM}")
                axes = self._set_multi_plots(2, shared_time=True, height_ratios=[1.0, 1.0])
                self._draw_signal_axis(
                    axes[0],
                    time_s,
                    processed,
                    label,
                    unit,
                    title=f"Processed Signal Used For Component Presence ({processing_label})",
                    hide_x_labels=True,
                )
                gate = self._numeric_field(self.fft_amplitude_gate_var, "FFT amplitude gate")
                axes[1].axis("off")
                axes[1].text(
                    0.5,
                    0.55,
                    f"No FFT components reached amplitude >= {gate:g} below {max_frequency:g} Hz.",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="#e9f1f6",
                    transform=axes[1].transAxes,
                )
                axes[1].text(
                    0.5,
                    0.42,
                    "Lower the FFT amplitude gate, enable a different filter, or inspect the FFT first.",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#96a6b4",
                    transform=axes[1].transAxes,
                )
                self._draw_canvas()
                self._set_result_rows([("FFT-gated bands", "None found"), ("Gate", f"{gate:g} {unit}")])
                self.status_var.set(f"No FFT-gated bands for {label}. Processing: {processing_label}.")
                return
            times, band_rows = self._compute_component_presence(processed, sample_rate, bands, max_frequency)
            threshold, threshold_source = self._resolve_presence_threshold(np.vstack([row["presence"] for row in band_rows]))
        except Exception as exc:
            messagebox.showerror("Cannot compute component presence chart", str(exc))
            return
        self.workspace_var.set(WORKSPACE_SPECTROGRAM)
        self.workspace_label_var.set(f"Workspace: {WORKSPACE_SPECTROGRAM}")
        axes = self._set_multi_plots(2, shared_time=True, height_ratios=[1.0, 1.0])
        self._draw_signal_axis(axes[0], time_s, processed, label, unit, title=f"Processed Signal Used For Component Presence ({processing_label})", hide_x_labels=True)
        self.secondary_ax = axes[1]
        self._draw_component_presence_axes(times, band_rows, threshold)
        gate = self._numeric_field(self.fft_amplitude_gate_var, "FFT amplitude gate")
        merge_width = self._numeric_field(self.merge_width_hz_var, "Merge nearby components")
        axes[1].set_title(f"FFT-Gated Component Presence (FFT >= {gate:g} {unit}, merge <= {merge_width:g} Hz, {processing_label})")
        axes[1].set_xlabel("Time [s]")
        axes[1].set_ylabel("Frequency [Hz]")
        axes[1].set_ylim(0, max_frequency)
        axes[1].grid(True, axis="x", alpha=0.22)
        self._draw_canvas()
        self._set_result_rows(
            [
                ("Workspace", WORKSPACE_SPECTROGRAM),
                ("View", "FFT-gated component presence"),
                ("Signal", label),
                ("Merged frequency bands", str(len(bands))),
                ("Time-presence threshold", f"{threshold:.4g} {threshold_source}"),
            ]
        )
        self.status_var.set(f"Showing FFT-gated presence chart for {label}.")

    def plot_thresholded_spectrogram(self) -> None:
        self.plot_component_presence_chart()

    def _set_single_plot(self) -> None:
        self._set_figure_canvas_height(1)
        self.figure.clear()
        self.secondary_ax = None
        self.primary_ax = self.figure.add_subplot(111)

    def _set_multi_plots(
        self,
        count: int,
        shared_time: bool,
        height_ratios: list[float] | None = None,
    ) -> list:
        self._set_figure_canvas_height(count)
        self.figure.clear()
        gridspec_kw = {"height_ratios": height_ratios} if height_ratios else None
        axes = self.figure.subplots(count, 1, sharex=shared_time, gridspec_kw=gridspec_kw)
        axes_list = list(np.atleast_1d(axes))
        self.primary_ax = axes_list[0]
        self.secondary_ax = axes_list[1] if len(axes_list) > 1 else None
        return axes_list

    def _set_figure_canvas_height(self, plot_count: int) -> None:
        self.current_plot_count = max(1, plot_count)
        visible_height = 0
        if self.plot_scroll_canvas is not None:
            visible_height = self.plot_scroll_canvas.winfo_height()
        page_height = max(360, int(visible_height) - 6) if visible_height > 50 else 640
        self.plot_canvas_height_px = page_height * self.current_plot_count
        width = 1200
        if self.plot_scroll_canvas is not None:
            current_width = self.plot_scroll_canvas.winfo_width()
            if current_width > 10:
                width = max(current_width - 4, 900)
        if self.canvas is not None:
            widget = self.canvas.get_tk_widget()
            widget.configure(width=width, height=self.plot_canvas_height_px)
            self.figure.set_size_inches(width / self.figure.dpi, self.plot_canvas_height_px / self.figure.dpi, forward=True)
        if self.plot_scroll_canvas is not None:
            self._refresh_plot_scroll_region(reset_view=True)

    def _draw_canvas(self) -> None:
        if self.canvas is None:
            return
        self.canvas.draw()
        self._refresh_plot_scroll_region(reset_view=False)

    def _refresh_plot_scroll_region(self, reset_view: bool = False) -> None:
        if self.plot_scroll_canvas is None:
            return
        self.update_idletasks()
        bbox = self.plot_scroll_canvas.bbox("all")
        if bbox is not None:
            self.plot_scroll_canvas.configure(scrollregion=bbox)
        if reset_view:
            self.plot_scroll_canvas.yview_moveto(0)

    def _draw_signal_axis(
        self,
        axis,
        time_s: np.ndarray,
        signal: np.ndarray,
        label: str,
        unit: str,
        title: str | None = None,
        hide_x_labels: bool = False,
    ) -> None:
        axis.clear()
        axis.plot(time_s, signal, linewidth=1.0, color="#5e8ca7")
        axis.set_title(title or f"Acceleration Signal: {label}")
        axis.set_ylabel(f"Amplitude [{unit}]")
        if hide_x_labels:
            axis.tick_params(axis="x", labelbottom=False)
        else:
            axis.set_xlabel("Time [s]")
        axis.grid(True, alpha=0.28)
        axis.tick_params(axis="both", labelsize=10)

    def _show_empty_state(self) -> None:
        self._set_single_plot()
        self.primary_ax.axis("off")
        self.primary_ax.text(
            0.5,
            0.58,
            "Select a signal from the library\nor load a manual CSV/PNG.",
            ha="center",
            va="center",
            fontsize=15,
            color="#e9f1f6",
            transform=self.primary_ax.transAxes,
        )
        self.primary_ax.text(
            0.5,
            0.42,
            "Choose Time-Variant Graph, FFT Graph, or Spectrogram for large-format analysis.",
            ha="center",
            va="center",
            fontsize=11,
            color="#96a6b4",
            transform=self.primary_ax.transAxes,
        )
        self._draw_canvas()

    def _set_result_rows(self, rows: list[tuple[str, str]]) -> None:
        self.latest_result_rows = rows
        self.result_summary_var.set(self._summarize_result_rows(rows))
        if self.result_tree is None:
            return
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        for metric, value in rows:
            self.result_tree.insert("", "end", values=(metric, value))

    def _summarize_result_rows(self, rows: list[tuple[str, str]]) -> str:
        if not rows:
            return "No results yet."
        preferred = [
            "Mean",
            "Variance",
            "Kurtosis (Pearson)",
            "Root mean square",
            "Skewness",
            "Crest factor",
            "Estimated period",
            "Estimated frequency",
            "Detected FFT peaks",
            "Detected time peaks",
            "Detected cross-corr peaks",
            "Minimum correlation",
        ]
        row_map = {metric: value for metric, value in rows}
        selected = [(metric, row_map[metric]) for metric in preferred if metric in row_map]
        if not selected:
            selected = rows[:6]
        return " | ".join(f"{metric}: {value}" for metric, value in selected[:8])

    def open_results_window(self) -> None:
        window = tk.Toplevel(self)
        window.title("VoltScope Studio - Full Results")
        window.configure(bg="#0f151b")
        window.geometry("760x430")
        frame = ttk.Frame(window, style="Card.TFrame", padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Full Results", style="Header.TLabel").pack(anchor="w", pady=(0, 10))
        tree = ttk.Treeview(frame, columns=("metric", "value"), show="headings", height=14)
        tree.heading("metric", text="Metric")
        tree.heading("value", text="Value")
        tree.column("metric", width=220, stretch=False)
        tree.column("value", width=480, stretch=True)
        tree.pack(fill="both", expand=True)
        for metric, value in self.latest_result_rows or [("Results", "No results have been calculated yet.")]:
            tree.insert("", "end", values=(metric, value))

    def _numeric_field(self, variable: tk.StringVar, label: str) -> float:
        text = variable.get().strip().replace(",", ".")
        if not text:
            raise ValueError(f"{label} cannot be empty.")
        return float(text)

    def _optional_float_field(self, variable: tk.StringVar) -> float | None:
        text = variable.get().strip().replace(",", ".")
        return None if not text else float(text)

    def _max_frequency(self, sample_rate: float) -> float:
        requested = self._numeric_field(self.max_frequency_hz_var, "Max displayed frequency")
        if requested <= 0:
            raise ValueError("Max displayed frequency must be greater than zero.")
        return float(min(requested, MAX_PLOT_FREQUENCY_HZ, sample_rate / 2.0))

    @staticmethod
    def _plot_limited_line(axis, x_values: np.ndarray, y_values: np.ndarray, color: str, max_points: int = 70000) -> None:
        x_values = np.asarray(x_values, dtype=float)
        y_values = np.asarray(y_values, dtype=float)
        step = max(1, int(np.ceil(len(x_values) / max_points)))
        axis.plot(x_values[::step], y_values[::step], linewidth=1.0, color=color)

    @staticmethod
    def _resample_to_rate(
        time_s: np.ndarray,
        signal: np.ndarray,
        sample_rate: float,
        target_rate: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        time_s = np.asarray(time_s, dtype=float)
        signal = np.asarray(signal, dtype=float)
        if len(time_s) < 2:
            raise ValueError("Signal is too short for resampling.")
        if np.any(np.diff(time_s) <= 0):
            raise ValueError("Signal time values must be strictly increasing.")
        if abs(sample_rate - target_rate) / max(target_rate, np.finfo(float).eps) <= 1e-5:
            return time_s, np.nan_to_num(signal, copy=False)
        dt = 1.0 / target_rate
        new_time = np.arange(float(time_s[0]), float(time_s[-1]) + dt * 0.5, dt)
        new_signal = np.interp(new_time, time_s, np.nan_to_num(signal, copy=False))
        return new_time, new_signal

    @staticmethod
    def _extract_template_segment(
        time_s: np.ndarray,
        signal: np.ndarray,
        sample_rate: float,
        start_s: float,
        duration_s: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        time_s = np.asarray(time_s, dtype=float)
        signal = np.asarray(signal, dtype=float)
        if len(time_s) < 2:
            raise ValueError("Template signal is too short.")
        available_start = float(time_s[0])
        available_end = float(time_s[-1])
        if start_s < available_start:
            start_s = available_start
        if start_s >= available_end:
            raise ValueError(f"Template start must be before the signal end ({available_end:.8g} s).")
        sample_count = int(round(duration_s * sample_rate))
        if sample_count < 32:
            raise ValueError("Template segment must contain at least 32 samples.")
        start_index = int(np.searchsorted(time_s, start_s, side="left"))
        end_index = min(len(signal), start_index + sample_count)
        if end_index - start_index < 32:
            raise ValueError("Template segment is too short after applying the requested start and length.")
        segment_time = time_s[start_index:end_index]
        segment_signal = np.nan_to_num(signal[start_index:end_index], copy=False)
        actual_start = float(segment_time[0])
        actual_duration = float(segment_time[-1] - segment_time[0])
        if actual_duration <= 0:
            raise ValueError("Template segment duration is zero.")
        return segment_time, segment_signal, actual_start, actual_duration

    @staticmethod
    def _normalized_template_cross_correlation(
        template_signal: np.ndarray,
        search_signal: np.ndarray,
        sample_rate: float,
        search_start_time: float,
        template_start_time: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        template = np.asarray(template_signal, dtype=float)
        search = np.asarray(search_signal, dtype=float)
        section_samples = len(template)
        if len(search) < section_samples:
            raise ValueError("Search signal B is shorter than the selected template segment from signal A.")
        reference = template - np.mean(template)
        reference_energy = float(np.dot(reference, reference))
        if reference_energy <= np.finfo(float).eps:
            raise ValueError("Template segment is almost constant; cross-correlation is not meaningful.")
        numerator = correlate(search, reference, mode="valid", method="fft")
        window = np.ones(section_samples, dtype=float)
        window_sum = fftconvolve(search, window, mode="valid")
        window_sum_sq = fftconvolve(search**2, window, mode="valid")
        window_energy = window_sum_sq - (window_sum**2 / section_samples)
        denominator = np.sqrt(np.maximum(window_energy, 0.0) * reference_energy)
        correlation = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=float),
            where=denominator > np.finfo(float).eps,
        )
        correlation = np.clip(correlation, -1.0, 1.0)
        search_starts = search_start_time + np.arange(len(correlation), dtype=float) / sample_rate
        delays = search_starts - template_start_time
        return correlation, search_starts, delays

    def _cross_correlation_peaks(
        self,
        correlation: np.ndarray,
        sample_rate: float,
        min_correlation: float,
    ) -> tuple[np.ndarray, dict]:
        values = np.asarray(correlation, dtype=float)
        requested_count = max(1, int(float(self.peak_count_var.get() or "10")))
        prominence = self._optional_float_field(self.peak_prominence_var)
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            return np.asarray([], dtype=int), {"method": "cross-correlation peak detector", "accepted_count": 0}
        if prominence is None:
            prominence = max(0.015, float(np.std(finite_values)) * 0.10)
        distance_text = self.peak_distance_var.get().strip()
        if distance_text:
            distance = max(1, int(float(distance_text)))
        else:
            distance = max(1, int(round(0.30 * sample_rate)))
        peaks, props = find_peaks(values, height=min_correlation, prominence=prominence, distance=distance)
        boundary_peaks: list[int] = []
        if len(values) == 1 and values[0] >= min_correlation:
            boundary_peaks.append(0)
        elif len(values) > 1:
            if values[0] >= min_correlation and values[0] >= values[1]:
                boundary_peaks.append(0)
            if values[-1] >= min_correlation and values[-1] >= values[-2]:
                boundary_peaks.append(len(values) - 1)
        if boundary_peaks:
            peaks = np.unique(np.concatenate((peaks, np.asarray(boundary_peaks, dtype=int))))
        if peaks.size == 0:
            props["method"] = "cross-correlation peak detector"
            props["accepted_count"] = 0
            props["minimum_correlation"] = min_correlation
            return peaks, props
        order = np.argsort(values[peaks])[::-1][:requested_count]
        selected = peaks[order]
        selected = selected[np.argsort(selected)]
        props["method"] = "cross-correlation peak detector"
        props["accepted_count"] = int(len(selected))
        props["minimum_correlation"] = min_correlation
        props["distance_samples"] = int(distance)
        props["prominence_used"] = float(prominence)
        return selected, props

    def _processed_signal(self, signal: np.ndarray, sample_rate: float) -> tuple[np.ndarray, str]:
        processed = np.asarray(signal, dtype=float).copy()
        steps: list[str] = []
        if self.remove_dc_var.get():
            processed = processed - np.mean(processed)
            steps.append("DC removed")
        if self.use_butterworth_filter_var.get():
            if len(processed) < 32:
                raise ValueError("The signal is too short for zero-phase Butterworth filtering.")
            mode = self.filter_mode_var.get()
            nyquist = sample_rate / 2.0
            low_hz = self._numeric_field(self.filter_low_hz_var, "Low cutoff")
            high_hz = self._numeric_field(self.filter_high_hz_var, "High cutoff")
            if mode == "Low-pass":
                cutoff = high_hz
                self._validate_cutoff(cutoff, nyquist, "High cutoff")
                b, a = butter(4, cutoff, btype="low", fs=sample_rate)
                steps.append(f"low-pass {cutoff:g} Hz")
            elif mode == "High-pass":
                cutoff = low_hz
                self._validate_cutoff(cutoff, nyquist, "Low cutoff")
                b, a = butter(4, cutoff, btype="high", fs=sample_rate)
                steps.append(f"high-pass {cutoff:g} Hz")
            else:
                self._validate_cutoff(low_hz, nyquist, "Low cutoff")
                self._validate_cutoff(high_hz, nyquist, "High cutoff")
                if low_hz >= high_hz:
                    raise ValueError("Low cutoff must be lower than high cutoff for band-pass filtering.")
                b, a = butter(4, [low_hz, high_hz], btype="band", fs=sample_rate)
                steps.append(f"band-pass {low_hz:g}-{high_hz:g} Hz")
            processed = filtfilt(b, a, processed)
        return processed, ", ".join(steps) if steps else "raw signal"

    @staticmethod
    def _validate_cutoff(cutoff_hz: float, nyquist_hz: float, label: str) -> None:
        if cutoff_hz <= 0 or cutoff_hz >= nyquist_hz:
            raise ValueError(f"{label} must be between 0 and Nyquist frequency ({nyquist_hz:g} Hz).")

    def _top_peaks(self, values: np.ndarray) -> tuple[np.ndarray, dict]:
        values = np.asarray(values, dtype=float)
        count = max(1, int(float(self.peak_count_var.get() or "10")))
        prominence = self._optional_float_field(self.peak_prominence_var)
        distance_text = self.peak_distance_var.get().strip()
        distance = int(float(distance_text)) if distance_text else None
        peaks, props = find_peaks(values, prominence=prominence, distance=distance)
        if peaks.size == 0 and prominence is not None:
            peaks, props = find_peaks(values, distance=distance)
        if peaks.size == 0:
            return peaks, props
        order = np.argsort(values[peaks])[::-1][:count]
        selected = peaks[order]
        return selected[np.argsort(selected)], props

    def _window_detect_time_peaks(self, time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
        values = np.asarray(signal, dtype=float)
        time_s = np.asarray(time_s, dtype=float)
        if len(values) < 3 or len(time_s) != len(values):
            raise ValueError("Need at least three time samples for window peak detection.")
        dt = float(np.median(np.diff(time_s)))
        if dt <= 0:
            raise ValueError("Time column must be strictly increasing for window peak detection.")
        sample_rate = 1.0 / dt
        requested_count = max(1, int(float(self.peak_count_var.get() or "10")))
        window_seconds = 2.0
        edge_margin_seconds = 0.3
        window_samples = min(len(values), max(5, int(round(window_seconds * sample_rate))))
        edge_samples = min(max(1, int(round(edge_margin_seconds * sample_rate))), max(1, window_samples // 4))
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            return np.asarray([], dtype=int), {"method": "2 s moving-window crop detector", "accepted_count": 0, "candidate_count": 0}

        robust_range = float(np.percentile(finite_values, 95) - np.percentile(finite_values, 5))
        minimum_contrast = max(np.finfo(float).eps, robust_range * 0.05)
        prominence = self._optional_float_field(self.peak_prominence_var)
        if prominence is None:
            prominence = max(np.finfo(float).eps, robust_range * 0.015, float(np.std(finite_values)) * 0.04)
        distance_text = self.peak_distance_var.get().strip()
        if distance_text:
            candidate_distance = max(1, int(float(distance_text)))
        else:
            candidate_distance = max(1, int(round(0.10 * sample_rate)))
        candidates, _props = find_peaks(values, prominence=prominence, distance=candidate_distance)
        if candidates.size == 0:
            candidates = np.asarray([int(np.argmax(values))], dtype=int)

        accepted: dict[int, float] = {}
        contrasts: dict[int, float] = {}
        half_window = window_samples // 2
        for candidate in candidates:
            start = int(candidate) - half_window
            start = max(0, min(start, len(values) - window_samples))
            end = start + window_samples
            if end <= start:
                continue
            window = values[start:end]
            max_rel = int(np.argmax(window))
            min_val = float(np.min(window))
            max_val = float(window[max_rel])
            max_idx = start + max_rel
            contrast = max_val - min_val
            if abs(max_idx - int(candidate)) > max(1, int(round(0.05 * sample_rate))):
                continue
            if max_rel < edge_samples or max_rel > window_samples - edge_samples - 1:
                continue
            if contrast < minimum_contrast:
                continue
            accepted[max_idx] = max_val
            contrasts[max_idx] = contrast

        merge_spacing = max(1, int(round(0.75 * sample_rate)))
        merged = self._merge_nearby_correlation_peaks(sorted(accepted), values, merge_spacing)
        if merged:
            order = np.argsort(values[merged])[::-1][:requested_count]
            merged = [merged[int(i)] for i in order]
            merged.sort()
        return np.asarray(merged, dtype=int), {
            "method": "2 s moving-window crop detector",
            "accepted_count": len(merged),
            "candidate_count": int(len(candidates)),
            "window_seconds": min(window_seconds, len(values) / sample_rate),
            "edge_margin_seconds": edge_samples / sample_rate,
            "minimum_contrast": minimum_contrast,
            "contrasts": np.asarray([contrasts.get(idx, np.nan) for idx in merged], dtype=float),
        }

    def _annotate_peaks(self, axis, x_values: np.ndarray, y_values: np.ndarray, peaks: np.ndarray) -> None:
        if len(peaks) == 0:
            return
        axis.scatter(x_values[peaks], y_values[peaks], color="#f05d5e", s=28, zorder=5)
        for idx, peak_idx in enumerate(peaks[:10], start=1):
            axis.annotate(
                str(idx),
                (x_values[peak_idx], y_values[peak_idx]),
                textcoords="offset points",
                xytext=(5, 6),
                fontsize=8,
                color="#f05d5e",
            )

    def _dominant_period_hint(self, signal: np.ndarray, sample_rate: float) -> dict[str, float] | None:
        freqs, amplitude = compute_fft(np.asarray(signal, dtype=float) - np.mean(signal), sample_rate)
        max_frequency = min(MAX_PLOT_FREQUENCY_HZ, sample_rate / 2.0)
        mask = (freqs >= 1.0) & (freqs <= max_frequency)
        if np.count_nonzero(mask) < 3:
            return None
        local_freqs = freqs[mask]
        local_amplitude = amplitude[mask]
        peak_index = int(np.argmax(local_amplitude))
        peak_frequency = float(local_freqs[peak_index])
        peak_amplitude = float(local_amplitude[peak_index])
        median = float(np.median(local_amplitude))
        mad = float(np.median(np.abs(local_amplitude - median)))
        p95 = float(np.percentile(local_amplitude, 95))
        required = max(p95 * 4.0, median + 12.0 * mad, np.finfo(float).eps)
        if peak_frequency <= 0.0 or peak_amplitude < required:
            return None
        return {
            "period_s": 1.0 / peak_frequency,
            "frequency_hz": peak_frequency,
            "amplitude": peak_amplitude,
            "quality": peak_amplitude / max(p95, np.finfo(float).eps),
        }

    def _period_correlation(self, signal: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        section_seconds = 20.0
        signal = np.asarray(signal, dtype=float)
        section_samples = int(round(section_seconds * sample_rate))
        if section_samples >= 32 and len(signal) >= section_samples + max(32, int(round(2.0 * sample_rate))):
            correlation, delays = self._template_correlation(signal, sample_rate, section_samples)
            return correlation, delays, {
                "mode": "template",
                "title": "20 s Template Correlation Against Full Signal",
                "description": "20 s normalized template-vs-full-signal correlation",
                "min_peak_delay_s": 0.5,
            }
        autocorr, delays = self._normalized_autocorrelation(signal, sample_rate)
        return autocorr, delays, {
            "mode": "classic",
            "title": "Normalized Autocorrelation",
            "description": "classic full-signal autocorrelation",
            "min_peak_delay_s": 0.0,
        }

    def _template_correlation(self, signal: np.ndarray, sample_rate: float, section_samples: int) -> tuple[np.ndarray, np.ndarray]:
        reference = signal[:section_samples]
        reference = reference - np.mean(reference)
        reference_energy = float(np.dot(reference, reference))
        if reference_energy <= np.finfo(float).eps:
            raise ValueError("20 second correlation reference is almost constant; cannot estimate period from it.")
        numerator = correlate(signal, reference, mode="valid", method="fft")
        window = np.ones(section_samples, dtype=float)
        window_sum = fftconvolve(signal, window, mode="valid")
        window_sum_sq = fftconvolve(signal**2, window, mode="valid")
        window_energy = window_sum_sq - (window_sum**2 / section_samples)
        denominator = np.sqrt(np.maximum(window_energy, 0.0) * reference_energy)
        correlation = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > np.finfo(float).eps)
        if correlation.size == 0:
            raise ValueError("Signal is too short for 20 second template correlation.")
        correlation = np.clip(correlation, -1.0, 1.0)
        delays = np.arange(len(correlation), dtype=float) / sample_rate
        return correlation, delays

    def _normalized_autocorrelation(self, signal: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray]:
        centered = np.asarray(signal, dtype=float) - np.mean(signal)
        if not np.any(np.abs(centered) > np.finfo(float).eps):
            raise ValueError("Autocorrelation cannot be computed on an almost constant signal.")
        full = correlate(centered, centered, mode="full", method="fft")
        autocorr = full[len(centered) - 1 :]
        autocorr = autocorr / autocorr[0]
        delays = np.arange(len(autocorr), dtype=float) / sample_rate
        return autocorr, delays

    def _autocorrelation_peaks(self, autocorr: np.ndarray, sample_rate: float, min_delay_s: float = 0.0) -> tuple[np.ndarray, dict]:
        search_start = max(1, int(round(min_delay_s * sample_rate)))
        if search_start >= len(autocorr) - 3:
            search_start = 1
        search_limit = len(autocorr) if min_delay_s > 0 else max(8, len(autocorr) // 2)
        search_duration_s = max(0.0, (search_limit - search_start) / sample_rate)
        if search_duration_s >= 4.0:
            peaks, props = self._windowed_correlation_peaks(autocorr, sample_rate, search_start, search_limit)
            return self._with_zero_lag_reference_peak(peaks), props
        search = autocorr[search_start:search_limit]
        prominence = max(0.006, float(np.std(search)) * 0.10)
        min_distance = max(1, int(sample_rate / MAX_PLOT_FREQUENCY_HZ / 2))
        if min_delay_s > 0:
            min_distance = max(min_distance, int(round(min_delay_s * sample_rate * 0.5)))
        peaks, props = find_peaks(search, prominence=prominence, height=0.02, distance=min_distance)
        peaks = peaks + search_start
        if peaks.size == 0:
            peaks, props = find_peaks(search, prominence=0.004, height=0.01, distance=min_distance)
            peaks = peaks + search_start
        return self._with_zero_lag_reference_peak(peaks), props

    @staticmethod
    def _with_zero_lag_reference_peak(peaks: np.ndarray) -> np.ndarray:
        """Autocorrelation is always maximal at zero lag; keep it visible and count it."""
        clean = np.asarray(peaks, dtype=int)
        clean = clean[clean > 0]
        return np.unique(np.concatenate((np.asarray([0], dtype=int), clean)))

    def _windowed_correlation_peaks(
        self,
        correlation: np.ndarray,
        sample_rate: float,
        search_start: int,
        search_limit: int,
    ) -> tuple[np.ndarray, dict]:
        window_seconds = 2.0
        edge_margin_seconds = 0.3
        window_samples = max(5, int(round(window_seconds * sample_rate)))
        edge_samples = max(1, int(round(edge_margin_seconds * sample_rate)))
        if search_limit - search_start < window_samples or window_samples <= 2 * edge_samples:
            return np.asarray([], dtype=int), {
                "method": "2 s moving-rectangle detector",
                "accepted_count": 0,
                "candidate_count": 0,
                "window_seconds": window_seconds,
                "edge_margin_seconds": edge_margin_seconds,
            }

        search = correlation[search_start:search_limit]
        finite_search = search[np.isfinite(search)]
        if finite_search.size == 0:
            return np.asarray([], dtype=int), {"method": "2 s moving-rectangle detector", "accepted_count": 0, "candidate_count": 0}
        robust_range = float(np.percentile(finite_search, 95) - np.percentile(finite_search, 5))
        minimum_contrast = max(0.025, robust_range * 0.04)
        candidate_prominence = max(0.004, float(np.std(finite_search)) * 0.08)
        candidate_distance = max(1, int(round(0.10 * sample_rate)))
        candidates, _props = find_peaks(search, prominence=candidate_prominence, distance=candidate_distance)
        candidates = candidates + search_start

        accepted: dict[int, float] = {}
        contrasts: dict[int, float] = {}
        half_window = window_samples // 2
        for candidate in candidates:
            start = int(candidate) - half_window
            start = max(search_start, min(start, search_limit - window_samples))
            end = start + window_samples
            if end > search_limit:
                continue
            window = correlation[start:end]
            max_rel = int(np.argmax(window))
            min_val = float(np.min(window))
            max_val = float(window[max_rel])
            max_idx = start + max_rel
            contrast = max_val - min_val
            if abs(max_idx - int(candidate)) > max(1, int(round(0.05 * sample_rate))):
                continue
            if max_rel < edge_samples or max_rel > window_samples - edge_samples - 1:
                continue
            if contrast < minimum_contrast:
                continue
            if max_val < max(0.02, float(np.percentile(finite_search, 60))):
                continue
            accepted[max_idx] = max_val
            contrasts[max_idx] = contrast

        merged = self._merge_nearby_correlation_peaks(sorted(accepted), correlation, int(round(0.75 * window_samples)))
        if merged:
            strongest = max(float(correlation[idx]) for idx in merged)
            height_floor = max(0.02, strongest * 0.40)
            merged = [idx for idx in merged if float(correlation[idx]) >= height_floor]
        return np.asarray(merged, dtype=int), {
            "method": "2 s moving-rectangle detector",
            "accepted_count": len(merged),
            "candidate_count": int(len(candidates)),
            "window_seconds": window_seconds,
            "edge_margin_seconds": edge_margin_seconds,
            "minimum_contrast": minimum_contrast,
            "contrasts": np.asarray([contrasts.get(idx, np.nan) for idx in merged], dtype=float),
            "prominences": np.asarray([accepted.get(idx, correlation[idx]) for idx in merged], dtype=float),
        }

    @staticmethod
    def _merge_nearby_correlation_peaks(indices: list[int], values: np.ndarray, min_spacing: int) -> list[int]:
        if not indices:
            return []
        merged: list[int] = [indices[0]]
        for idx in indices[1:]:
            previous = merged[-1]
            if idx - previous < min_spacing:
                if values[idx] > values[previous]:
                    merged[-1] = idx
            else:
                merged.append(idx)
        return merged

    @staticmethod
    def _estimate_period(
        delays: np.ndarray,
        autocorr: np.ndarray,
        peak_indices: np.ndarray,
        period_hint: dict[str, float] | None = None,
    ) -> dict[str, object]:
        sample_dt = float(delays[1] - delays[0]) if len(delays) > 1 else 0.0
        if len(peak_indices) < 2:
            return {
                "period_s": None,
                "status": "No period: only the zero-lag reference peak was found.",
                "cleaned_distance_count": 0,
                "matched_peak_count": 1 if len(peak_indices) else 0,
                "period_consistency": float("nan"),
            }
        all_peak_delays = delays[peak_indices]
        all_peak_heights = autocorr[peak_indices]
        nonzero_mask = all_peak_delays > max(sample_dt * 0.5, np.finfo(float).eps)
        peak_delays = all_peak_delays[nonzero_mask]
        peak_heights = all_peak_heights[nonzero_mask]
        if len(peak_delays) == 0:
            return {
                "period_s": None,
                "status": "No period: only the zero-lag reference peak was found.",
                "cleaned_distance_count": 0,
                "matched_peak_count": 1,
                "period_consistency": float("nan"),
            }
        strong_mask = peak_heights >= max(0.015, float(np.max(peak_heights)) * 0.06)
        peak_delays = peak_delays[strong_mask]
        peak_heights = peak_heights[strong_mask]
        if len(peak_delays) == 0:
            return {
                "period_s": None,
                "status": "No period: no non-zero correlation peak passed the strength threshold.",
                "cleaned_distance_count": 0,
                "matched_peak_count": 1,
                "period_consistency": float("nan"),
            }

        candidates: list[tuple[float, bool]] = []
        if period_hint is not None:
            hinted_period = float(period_hint["period_s"])
            for candidate in (hinted_period, hinted_period * 2.0, hinted_period / 2.0):
                candidates.append((candidate, True))
        if period_hint is None:
            candidates.extend((float(candidate), False) for candidate in peak_delays[: min(80, len(peak_delays))])

        best: dict[str, object] | None = None
        for candidate, guided in candidates:
            result = AnalysisTab._evaluate_period_candidate(
                peak_delays,
                peak_heights,
                candidate,
                sample_dt,
                guided_by_fft=guided,
            )
            if result is None:
                continue
            score = float(result["score"])
            if period_hint is not None and guided:
                hint_error = abs(float(result["period_s"]) - float(period_hint["period_s"])) / float(period_hint["period_s"])
                score += 25.0 - 20.0 * hint_error
            if best is None or score > float(best["score"]):
                best = {**result, "score": score, "guided_by_fft": guided}
        if best is None:
            if period_hint is not None:
                return {
                    "period_s": None,
                    "status": (
                        "No period: autocorrelation peaks did not support the dominant FFT "
                        f"frequency ({period_hint['frequency_hz']:.5g} Hz)."
                    ),
                    "cleaned_distance_count": 0,
                    "matched_peak_count": int(len(peak_delays)) + 1,
                    "period_consistency": float("nan"),
                }
            return {
                "period_s": None,
                "status": "No period: non-zero autocorrelation peaks do not form a usable repeat.",
                "cleaned_distance_count": 0,
                "matched_peak_count": int(len(peak_delays)) + 1,
                "period_consistency": float("nan"),
            }

        period_s = float(best["period_s"])
        if int(best.get("matched_peak_count", 0)) == 1:
            status = "Period estimated from zero-lag reference plus the first detected repeat peak."
        elif bool(best.get("guided_by_fft")) and period_hint is not None:
            estimated_frequency = 1.0 / period_s
            fft_frequency = float(period_hint["frequency_hz"])
            if abs(estimated_frequency - fft_frequency) / fft_frequency <= 0.20:
                status = (
                    "Period estimated from autocorrelation peaks near the dominant FFT frequency "
                    f"({fft_frequency:.5g} Hz)."
                )
            else:
                status = (
                    "Repeated base period found by autocorrelation; dominant FFT "
                    f"({fft_frequency:.5g} Hz) is likely a harmonic of the repeat frequency "
                    f"({estimated_frequency:.5g} Hz)."
                )
        else:
            status = "Period estimated from zero-lag reference and repeated autocorrelation peak spacing."
        return {
            "period_s": period_s,
            "status": status,
            "cleaned_distance_count": int(best["cleaned_distance_count"]),
            "matched_peak_count": int(best["matched_peak_count"]) + 1,
            "period_consistency": float(best["period_consistency"]),
        }

    @staticmethod
    def _evaluate_period_candidate(
        peak_delays: np.ndarray,
        peak_heights: np.ndarray,
        candidate: float,
        sample_dt: float,
        guided_by_fft: bool,
    ) -> dict[str, float] | None:
        if candidate <= max(2.0 * sample_dt, np.finfo(float).eps):
            return None
        max_lag = min(float(peak_delays[-1]), candidate * 80.0)
        max_multiple = int(max_lag / candidate)
        if max_multiple < 1:
            return None
        tolerance = max(candidate * (0.18 if guided_by_fft else 0.12), sample_dt * 2.5)
        matched_lags: list[float] = []
        matched_heights: list[float] = []
        matched_multiples: list[int] = []
        for multiple in range(1, max_multiple + 1):
            target = multiple * candidate
            matching = np.flatnonzero(np.abs(peak_delays - target) <= tolerance)
            if matching.size == 0:
                continue
            strongest = matching[int(np.argmax(peak_heights[matching]))]
            matched_lags.append(float(peak_delays[strongest]))
            matched_heights.append(float(peak_heights[strongest]))
            matched_multiples.append(multiple)
        if len(matched_lags) < 1:
            return None

        lags = np.asarray(matched_lags, dtype=float)
        multiples = np.asarray(matched_multiples, dtype=float)
        period_estimates: list[float] = [float(lag / multiple) for lag, multiple in zip(lags, multiples, strict=False)]
        if len(lags) > 1:
            multiple_gaps = np.diff(multiples)
            lag_gaps = np.diff(lags)
            valid_gaps = multiple_gaps > 0
            period_estimates.extend((lag_gaps[valid_gaps] / multiple_gaps[valid_gaps]).astype(float).tolist())

        max_error = 0.25 if guided_by_fft else 0.18
        estimates = np.asarray(
            [period for period in period_estimates if period > 0.0 and abs(period - candidate) / candidate <= max_error],
            dtype=float,
        )
        if len(estimates) < 1:
            return None
        median = float(np.median(estimates))
        mad = float(np.median(np.abs(estimates - median)))
        if mad <= np.finfo(float).eps:
            keep = np.abs(estimates - median) <= max(median * 0.08, sample_dt)
        else:
            modified_z = 0.6745 * np.abs(estimates - median) / mad
            keep = modified_z <= 3.5
        cleaned = estimates[keep]
        if len(cleaned) < 1:
            return None
        period_s = float(np.median(cleaned))
        consistency = float(np.std(cleaned) / period_s) if period_s and len(cleaned) > 1 else 0.0
        if not np.isfinite(consistency) or (len(cleaned) > 1 and consistency > (0.16 if guided_by_fft else 0.12)):
            return None
        coverage = len(matched_lags) / min(max_multiple, 20)
        mean_height = float(np.mean(matched_heights))
        score = float(len(matched_lags) * 2.0 + mean_height * 3.0 + coverage * 2.0 - consistency * 12.0)
        return {
            "period_s": period_s,
            "candidate_s": candidate,
            "score": score,
            "cleaned_distance_count": float(len(cleaned)),
            "matched_peak_count": float(len(matched_lags)),
            "period_consistency": consistency,
        }

    def _isolate_period(
        self,
        time_s: np.ndarray,
        signal: np.ndarray,
        sample_rate: float,
        period_result: dict[str, object],
    ) -> dict[str, np.ndarray] | None:
        period_s = period_result.get("period_s")
        if period_s is None:
            return None
        period_samples = max(2, int(round(float(period_s) * sample_rate)))
        if period_samples >= len(signal):
            return None
        peaks, _props = self._top_peaks(signal)
        start = 0
        for peak in peaks:
            if peak + period_samples <= len(signal):
                start = int(peak)
                break
        end = start + period_samples
        return {
            "time_s": time_s[start:end] - time_s[start],
            "signal": signal[start:end],
        }

    def _window_values(self, length: int) -> tuple[np.ndarray, str]:
        method = self.window_method_var.get()
        if length < 2:
            raise ValueError("Need at least two samples to apply a window.")
        if method == "Rectangular":
            return np.ones(length), "Rectangular"
        if method == "Flat top":
            return windows.flattop(length, sym=False), "Flat top"
        if method == "Kaiser-Bessel":
            beta = self._numeric_field(self.kaiser_beta_var, "Kaiser beta")
            return windows.kaiser(length, beta, sym=False), f"Kaiser-Bessel beta={beta:g}"
        return np.hanning(length), "Hanning/Hann"

    @staticmethod
    def _format_peak_prominence(props: dict) -> str:
        if props.get("method") == "2 s moving-rectangle detector":
            contrasts = props.get("contrasts")
            contrast_text = ""
            if contrasts is not None and len(contrasts):
                contrast_text = f", median contrast={np.nanmedian(contrasts):.5g}"
            return (
                f"2 s moving rectangle, {props.get('accepted_count', 0)}/{props.get('candidate_count', 0)} accepted"
                f"{contrast_text}, edge margin={props.get('edge_margin_seconds', 0.3):g} s"
            )
        prominences = props.get("prominences")
        if prominences is None or len(prominences) == 0:
            return "Automatic"
        return f"median={np.median(prominences):.5g}, max={np.max(prominences):.5g}"

    @staticmethod
    def _format_window_detector(props: dict[str, object]) -> str:
        contrasts = props.get("contrasts")
        contrast_text = ""
        if contrasts is not None and len(contrasts):
            contrast_text = f", median contrast={np.nanmedian(contrasts):.5g}"
        return (
            f"{props.get('window_seconds', 2.0):g} s moving window, "
            f"{props.get('accepted_count', 0)}/{props.get('candidate_count', 0)} accepted"
            f"{contrast_text}, edge margin={props.get('edge_margin_seconds', 0.3):g} s"
        )

    def _select_component_bands(
        self,
        freqs: np.ndarray,
        amplitude: np.ndarray,
        max_frequency: float,
    ) -> list[dict[str, float]]:
        gate = self._numeric_field(self.fft_amplitude_gate_var, "FFT amplitude gate")
        merge_width = max(0.0, self._numeric_field(self.merge_width_hz_var, "Merge nearby components"))
        mask = (freqs > 0.0) & (freqs <= max_frequency) & (amplitude >= gate)
        if self.use_frequency_window_var.get():
            low_hz = self._numeric_field(self.window_low_hz_var, "Frequency window low")
            high_hz = self._numeric_field(self.window_high_hz_var, "Frequency window high")
            if low_hz < 0 or high_hz <= low_hz:
                raise ValueError("Frequency window must have 0 <= low < high.")
            mask &= (freqs >= low_hz) & (freqs <= min(high_hz, max_frequency))
        selected_freqs = freqs[mask]
        selected_amplitudes = amplitude[mask]
        if selected_freqs.size == 0:
            return []

        diffs = np.diff(freqs[freqs <= max_frequency])
        bin_width = float(np.median(diffs)) if diffs.size else 1.0
        merge_gap = max(merge_width, bin_width * 1.5)
        padding = max(bin_width, merge_width * 0.5, 1.0)
        bands: list[dict[str, float]] = []
        current_freqs: list[float] = []
        current_amps: list[float] = []

        def finish_band() -> None:
            band_freqs = np.asarray(current_freqs, dtype=float)
            band_amps = np.asarray(current_amps, dtype=float)
            center = float(np.average(band_freqs, weights=np.maximum(band_amps, np.finfo(float).eps)))
            low = float(max(0.0, np.min(band_freqs) - padding))
            high = float(min(max_frequency, np.max(band_freqs) + padding))
            bands.append(
                {
                    "low": low,
                    "high": max(high, min(max_frequency, low + bin_width)),
                    "center": center,
                    "peak_fft": float(np.max(band_amps)),
                }
            )

        for freq, amp in zip(selected_freqs, selected_amplitudes, strict=False):
            if current_freqs and freq - current_freqs[-1] > merge_gap:
                finish_band()
                current_freqs = []
                current_amps = []
            current_freqs.append(float(freq))
            current_amps.append(float(amp))
        finish_band()
        return bands

    def _spectrogram_window(self, sample_count: int) -> tuple[int, int, int]:
        if sample_count < 64:
            raise ValueError("Need at least 64 samples for time-frequency analysis.")
        nperseg = min(4096, max(512, sample_count // 96))
        nperseg = min(nperseg, sample_count)
        noverlap = min(nperseg - 1, int(nperseg * 0.90))
        nfft = max(4096, int(2 ** np.ceil(np.log2(nperseg * 4))))
        return nperseg, noverlap, nfft

    def _compute_component_presence(
        self,
        signal: np.ndarray,
        sample_rate: float,
        bands: list[dict[str, float]],
        max_frequency: float,
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray | float]]]:
        nperseg, noverlap, nfft = self._spectrogram_window(len(signal))
        freqs, times, magnitude = spectrogram(
            signal,
            fs=sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            scaling="spectrum",
            mode="magnitude",
        )
        freq_mask = freqs <= max_frequency
        freqs = freqs[freq_mask]
        magnitude = magnitude[freq_mask, :]
        rows: list[dict[str, np.ndarray | float]] = []
        for band in bands:
            band_mask = (freqs >= band["low"]) & (freqs <= band["high"])
            if not np.any(band_mask):
                nearest = int(np.argmin(np.abs(freqs - band["center"])))
                band_mask[nearest] = True
            level = np.max(magnitude[band_mask, :], axis=0)
            reference = float(np.quantile(level, 0.98))
            if reference <= np.finfo(float).eps:
                reference = float(np.max(level))
            if reference <= np.finfo(float).eps:
                presence = np.zeros_like(level)
            else:
                presence = np.clip(level / reference, 0.0, 1.0)
            rows.append({**band, "presence": presence})
        return times, rows

    def _draw_component_presence_axes(
        self,
        times: np.ndarray,
        band_rows: list[dict[str, np.ndarray | float]],
        threshold: float,
    ) -> None:
        if times.size < 2:
            raise ValueError("Not enough spectrogram time slices to draw the component presence chart.")
        dt = float(np.median(np.diff(times)))
        for row in band_rows:
            center = float(row["center"])
            low = float(row["low"])
            high = float(row["high"])
            height = max(high - low, 8.0)
            presence = np.asarray(row["presence"], dtype=float)
            self.secondary_ax.hlines(center, times[0], times[-1], color="#7f8b93", linewidth=0.45, alpha=0.35)
            active = presence >= threshold
            if not np.any(active):
                continue
            start_idx: int | None = None
            for idx, is_active in enumerate(np.r_[active, False]):
                if is_active and start_idx is None:
                    start_idx = idx
                elif not is_active and start_idx is not None:
                    end_idx = idx
                    avg_presence = float(np.mean(presence[start_idx:end_idx]))
                    self.secondary_ax.broken_barh(
                        [(float(times[start_idx]), max(dt, float(times[end_idx - 1] - times[start_idx] + dt)))],
                        (center - height / 2.0, height),
                        facecolors="#111111",
                        edgecolors="#111111",
                        alpha=0.30 + 0.65 * avg_presence,
                    )
                    start_idx = None
        centers = [float(row["center"]) for row in band_rows]
        if len(centers) <= 18:
            self.secondary_ax.set_yticks(centers)
            self.secondary_ax.set_yticklabels([f"{center:.0f}" for center in centers])

    def _compute_spectrogram_presence(
        self,
        signal: np.ndarray,
        sample_rate: float,
    ) -> tuple[list[float], np.ndarray, float, str]:
        nperseg, noverlap, nfft = self._spectrogram_window(len(signal))
        freqs, times, power = spectrogram(
            signal,
            fs=sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            scaling="density",
        )
        max_frequency = self._max_frequency(sample_rate)
        freq_mask = freqs <= max_frequency
        freqs = freqs[freq_mask]
        power = power[freq_mask, :]
        power_db = 10.0 * np.log10(power + np.finfo(float).eps)
        mode = self.spectrogram_scale_var.get()
        if mode == "Relative to signal":
            reference_db = float(np.quantile(power_db, 0.995))
            mode_label = "robust relative scale"
        else:
            reference_db = float(self.global_reference_db_var.get())
            mode_label = "global scale"
        presence = np.power(10.0, (power_db - reference_db) / 10.0)
        presence = np.clip(presence, 0.0, 1.0)
        extent = [float(times[0]), float(times[-1]), float(freqs[0]), float(freqs[-1])]
        return extent, presence, reference_db, mode_label

    def _resolve_presence_threshold(self, presence: np.ndarray) -> tuple[float, str]:
        if self.use_recommended_threshold_var.get():
            return self._recommended_presence_threshold(presence), "(recommended)"
        threshold = float(self.presence_threshold_var.get())
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Manual threshold must be between 0 and 1.")
        return threshold, "(manual)"

    @staticmethod
    def _recommended_presence_threshold(presence: np.ndarray) -> float:
        flattened = presence.ravel()
        if flattened.size == 0:
            return 0.35
        peak_band = float(np.quantile(flattened, 0.995))
        return float(max(0.20, min(0.70, peak_band * 0.50)))
