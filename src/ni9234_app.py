"""VoltScope Studio desktop application entrypoint."""
from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
import tkinter as tk
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.branding import COLORS, apply_window_branding, configure_style, title_copy
from app.common import APP_NAME
from app.dependency_tab import DependencyTab


class VoltScopeStudioApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.window_logo = None
        self.header_logo = None
        self.title(APP_NAME)
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        width = max(960, min(1280, screen_w - 40))
        height = max(720, min(900, screen_h - 80))
        self.geometry(f"{width}x{height}+0+0")
        self.minsize(min(960, width), min(720, height))
        configure_style(self)
        self.window_logo = apply_window_branding(self)
        self._build()
        try:
            self.state("zoomed")
        except tk.TclError:
            pass

    def _build(self) -> None:
        shell = ttk.Frame(self, style="Root.TFrame", padding=(10, 10, 10, 10))
        shell.pack(fill="both", expand=True)

        banner = ttk.Frame(shell, style="Card.TFrame", padding=(8, 4))
        banner.pack(fill="x")
        self._build_banner(banner)

        notebook = ttk.Notebook(shell)
        notebook.pack(fill="both", expand=True, pady=(8, 0))

        dependency_tab = DependencyTab(notebook)
        acquisition_tab = self._optional_tab(notebook, "app.acquisition_tab", "AcquisitionTab")
        analysis_tab = self._optional_tab(notebook, "app.analysis_tab", "AnalysisTab")
        notebook.add(dependency_tab, text="Dependency Installation")
        notebook.add(acquisition_tab, text="Data Acquisition")
        notebook.add(analysis_tab, text="Data Analysis")

    def _build_banner(self, banner: ttk.Frame) -> None:
        left = ttk.Frame(banner, style="Card.TFrame")
        left.pack(side="left", fill="x", expand=True)

        title, subtitle = title_copy()
        title_col = ttk.Frame(left, style="Card.TFrame")
        title_col.pack(side="left", fill="x", expand=True)
        ttk.Label(title_col, text=f"{title} - {subtitle}", style="CardBody.TLabel").pack(anchor="w")

        right = ttk.Frame(banner, style="Card.TFrame")
        right.pack(side="right", anchor="center")
        ttk.Label(right, text="Windows Desktop App", style="Badge.TLabel").pack(anchor="e")

    def _optional_tab(self, notebook: ttk.Notebook, module_name: str, class_name: str) -> ttk.Frame:
        try:
            module = import_module(module_name)
            tab_class = getattr(module, class_name)
            return tab_class(notebook)
        except Exception as exc:
            frame = ttk.Frame(notebook, style="Root.TFrame", padding=24)
            ttk.Label(frame, text="This section could not load yet.", style="Header.TLabel").pack(anchor="w")
            ttk.Label(
                frame,
                text=(
                    "VoltScope Studio hit a Python import problem while loading this tab. "
                    "Use the Dependency Installation tab first, then reopen the app."
                ),
                style="Subtle.TLabel",
                wraplength=760,
            ).pack(anchor="w", pady=(8, 12))
            ttk.Label(frame, text=f"Import error: {exc}", style="Status.TLabel", wraplength=760).pack(anchor="w")
            return frame


def main() -> int:
    app = VoltScopeStudioApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
