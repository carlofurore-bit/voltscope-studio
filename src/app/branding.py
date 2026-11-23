"""Visual branding and window styling for VoltScope Studio."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .common import APP_NAME, APP_SUBTITLE, find_asset


COLORS = {
    "bg": "#0f151b",
    "panel": "#19222c",
    "panel_alt": "#223342",
    "text": "#e9f1f6",
    "muted": "#96a6b4",
    "steel": "#5e8ca7",
    "amber": "#f0a53a",
    "amber_dark": "#c67a10",
    "crop_bg": "#f0a53a",
    "crop_soft": "#ffe2ad",
    "crop_button": "#0f151b",
    "danger": "#d2625c",
    "line": "#2d3a46",
}


def configure_style(root: tk.Tk) -> None:
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 10), background=COLORS["bg"], foreground=COLORS["text"])
    style.configure("Root.TFrame", background=COLORS["bg"])
    style.configure("Card.TFrame", background=COLORS["panel"])
    style.configure("CardAlt.TFrame", background=COLORS["panel_alt"])
    style.configure("Crop.TFrame", background=COLORS["crop_bg"])
    style.configure("TSeparator", background=COLORS["line"])
    style.configure("TFrame", background=COLORS["bg"])
    style.configure("TNotebook", background=COLORS["bg"], borderwidth=0, tabmargins=(10, 8, 10, 0))
    style.configure(
        "TNotebook.Tab",
        padding=(22, 11),
        font=("Segoe UI Semibold", 10),
        background=COLORS["panel"],
        foreground=COLORS["muted"],
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", COLORS["amber"]), ("active", COLORS["panel_alt"])],
        foreground=[("selected", "#0f151b"), ("active", COLORS["text"])],
    )
    style.configure("Header.TLabel", font=("Segoe UI Semibold", 22), background=COLORS["bg"], foreground=COLORS["text"])
    style.configure("Subtle.TLabel", font=("Segoe UI", 10), background=COLORS["bg"], foreground=COLORS["muted"])
    style.configure("Card.TLabel", background=COLORS["panel"], foreground=COLORS["text"])
    style.configure("CardHeader.TLabel", font=("Segoe UI Semibold", 22), background=COLORS["panel"], foreground=COLORS["text"])
    style.configure("CardTitle.TLabel", font=("Segoe UI Semibold", 13), background=COLORS["panel"], foreground=COLORS["text"])
    style.configure("CardBody.TLabel", font=("Segoe UI", 10), background=COLORS["panel"], foreground=COLORS["muted"])
    style.configure("SubtleCard.TLabel", font=("Segoe UI", 10), background=COLORS["panel"], foreground=COLORS["muted"])
    style.configure("CropTitle.TLabel", font=("Segoe UI Semibold", 13), background=COLORS["crop_bg"], foreground="#0f151b")
    style.configure("CropBody.TLabel", font=("Segoe UI Semibold", 10), background=COLORS["crop_bg"], foreground="#23313d")
    style.configure("CropStatus.TLabel", font=("Segoe UI", 10), background=COLORS["crop_bg"], foreground="#243342")
    style.configure(
        "Badge.TLabel",
        font=("Segoe UI Semibold", 9),
        background=COLORS["amber"],
        foreground="#0f151b",
        padding=(10, 5),
    )
    style.configure("Status.TLabel", font=("Segoe UI Semibold", 10), background=COLORS["bg"], foreground=COLORS["steel"])
    style.configure("TableHead.TLabel", font=("Segoe UI Semibold", 9), background=COLORS["panel_alt"], foreground=COLORS["text"])
    style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["text"])
    style.configure("TLabelframe", background=COLORS["panel"], borderwidth=1, relief="solid", bordercolor=COLORS["line"])
    style.configure("TLabelframe.Label", background=COLORS["panel"], foreground=COLORS["amber"], font=("Segoe UI Semibold", 10))
    style.configure(
        "Accent.TButton",
        font=("Segoe UI Semibold", 10),
        padding=(16, 10),
        background=COLORS["amber"],
        foreground="#0f151b",
        borderwidth=0,
    )
    style.map(
        "Accent.TButton",
        background=[("pressed", COLORS["amber_dark"]), ("active", "#ffbb62")],
        foreground=[("disabled", "#505a64")],
    )
    style.configure(
        "Secondary.TButton",
        font=("Segoe UI Semibold", 10),
        padding=(14, 10),
        background=COLORS["panel_alt"],
        foreground=COLORS["text"],
        borderwidth=0,
    )
    style.map("Secondary.TButton", background=[("active", "#2b4355"), ("pressed", "#1e3343")])
    style.configure(
        "CropAction.TButton",
        font=("Segoe UI Semibold", 10),
        padding=(14, 9),
        background=COLORS["crop_button"],
        foreground=COLORS["text"],
        borderwidth=0,
    )
    style.map("CropAction.TButton", background=[("active", "#263644"), ("pressed", "#05080c")])
    style.configure(
        "CropSecondary.TButton",
        font=("Segoe UI Semibold", 10),
        padding=(14, 9),
        background=COLORS["crop_soft"],
        foreground="#0f151b",
        borderwidth=0,
    )
    style.map("CropSecondary.TButton", background=[("active", "#fff0cf"), ("pressed", "#e2bd78")])
    style.configure(
        "Danger.TButton",
        font=("Segoe UI Semibold", 10),
        padding=(14, 10),
        background=COLORS["danger"],
        foreground=COLORS["text"],
        borderwidth=0,
    )
    style.map("Danger.TButton", background=[("active", "#e07770"), ("pressed", "#b24b45")])
    style.configure("TCheckbutton", background=COLORS["panel"], foreground=COLORS["text"])
    style.configure("Crop.TCheckbutton", background=COLORS["crop_bg"], foreground="#0f151b", font=("Segoe UI Semibold", 10))
    style.configure("TEntry", fieldbackground="#0f151b", foreground=COLORS["text"], bordercolor=COLORS["line"])
    style.configure("TCombobox", fieldbackground="#0f151b", foreground=COLORS["text"], bordercolor=COLORS["line"])


def apply_window_branding(root: tk.Tk) -> tk.PhotoImage | None:
    root.title(APP_NAME)
    root.configure(bg=COLORS["bg"])
    png = find_asset("voltscope_logo_256.png")
    ico = find_asset("voltscope_icon.ico")
    logo_image = None
    if png:
        try:
            logo_image = tk.PhotoImage(file=str(png))
            root.iconphoto(True, logo_image)
        except tk.TclError:
            logo_image = None
    if ico:
        try:
            root.iconbitmap(str(ico))
        except tk.TclError:
            pass
    return logo_image


def title_copy() -> tuple[str, str]:
    return APP_NAME, APP_SUBTITLE
