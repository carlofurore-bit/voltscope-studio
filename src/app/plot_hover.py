"""Matplotlib cursor readout helpers for VoltScope Studio."""
from __future__ import annotations

import math


class PlotHoverReadout:
    """Show x/y data coordinates beside the cursor on a Matplotlib Tk canvas."""

    def __init__(self, canvas) -> None:
        self.canvas = canvas
        self.annotation = None
        self._last_text = ""
        self._last_axis = None
        self._motion_cid = canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._leave_cid = canvas.mpl_connect("figure_leave_event", self._hide)

    def _on_motion(self, event) -> None:
        axis = event.inaxes
        if axis is None or event.xdata is None or event.ydata is None or not axis.has_data():
            self._hide()
            return

        if self.annotation is None or self._last_axis is not axis:
            self._hide(redraw=False)
            self.annotation = axis.annotate(
                "",
                xy=(0, 0),
                xytext=(14, 14),
                textcoords="offset points",
                fontsize=9,
                color="#ecf4ff",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "#0b1016",
                    "edgecolor": "#f0a53a",
                    "alpha": 0.94,
                },
                arrowprops={"arrowstyle": "->", "color": "#f0a53a", "linewidth": 0.8},
                zorder=1000,
            )
            self._last_axis = axis

        text = f"x = {self._format_value(event.xdata)}\ny = {self._format_value(event.ydata)}"
        if text == self._last_text and self.annotation.get_visible():
            return
        self._last_text = text
        self.annotation.xy = (event.xdata, event.ydata)
        self.annotation.set_text(text)
        self.annotation.set_visible(True)
        self.canvas.draw_idle()

    def _hide(self, _event=None, redraw: bool = True) -> None:
        if self.annotation is None or not self.annotation.get_visible():
            return
        self.annotation.set_visible(False)
        self._last_text = ""
        if redraw:
            self.canvas.draw_idle()

    @staticmethod
    def _format_value(value: float) -> str:
        if not math.isfinite(value):
            return "nan"
        abs_value = abs(value)
        if abs_value == 0:
            return "0"
        if abs_value < 1e-3 or abs_value >= 1e5:
            return f"{value:.4e}"
        if abs_value < 1:
            return f"{value:.6f}"
        if abs_value < 1000:
            return f"{value:.4f}"
        return f"{value:.2f}"
