"""Dependency installation and verification tab for VoltScope Studio."""
from __future__ import annotations

import subprocess
import tkinter as tk
from tkinter import messagebox, ttk

from .common import (
    APP_NAME,
    IS_FROZEN,
    PROJECT_ROOT,
    REQUIREMENTS,
    VENV_PYTHON,
    find_ni_max,
    find_ni_package_manager,
    iter_requirement_status,
    python_executable,
    run_command,
    run_in_thread,
)


class DependencyTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="Root.TFrame", padding=18)
        self._busy = False
        self._build()

    def _build(self) -> None:
        ttk.Label(self, text="Dependency Installation", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            self,
            text=(
                "Inspect the current Windows machine, repair the Python environment when needed, "
                "and launch NI-DAQmx / NI MAX installation from inside the app."
            ),
            style="Subtle.TLabel",
            wraplength=940,
        ).pack(anchor="w", pady=(4, 14))

        top = ttk.Frame(self, style="Root.TFrame")
        top.pack(fill="x")

        summary = ttk.Frame(top, style="Card.TFrame", padding=16)
        summary.pack(side="left", fill="both", expand=True)
        ttk.Label(summary, text="Current workflow", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(
            summary,
            text=(
                "1. Check requirements.\n"
                "2. Install missing Python modules if needed.\n"
                "3. Launch the NI installer helper.\n"
                "4. Confirm installation and verify the cDAQ channels."
            ),
            style="CardBody.TLabel",
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

        runtime = ttk.Frame(top, style="CardAlt.TFrame", padding=16)
        runtime.pack(side="left", fill="both", padx=(14, 0))
        ttk.Label(runtime, text="Runtime mode", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(
            runtime,
            text="Packaged app runtime bundled" if IS_FROZEN else "Developer/source runtime with .venv repair",
            style="CardBody.TLabel",
            wraplength=280,
        ).pack(anchor="w", pady=(8, 0))

        action_row = ttk.Frame(self, style="Root.TFrame")
        action_row.pack(fill="x", pady=(14, 10))
        self.check_button = ttk.Button(
            action_row,
            text="Check computer requirements already fulfilled",
            command=self.check_requirements,
            style="Secondary.TButton",
        )
        self.check_button.pack(side="left", padx=(0, 8))
        self.install_button = ttk.Button(
            action_row,
            text="Download remaining modules",
            command=self.install_remaining,
            style="Accent.TButton",
        )
        self.install_button.pack(side="left", padx=(0, 8))
        self.confirm_button = ttk.Button(
            action_row,
            text="Confirm NI installation finished",
            command=self.check_requirements,
            style="Secondary.TButton",
            state="disabled",
        )
        self.confirm_button.pack(side="left", padx=(0, 8))
        ttk.Button(
            action_row,
            text="Open NI MAX",
            command=self.open_ni_max,
            style="Secondary.TButton",
        ).pack(side="left")

        log_card = ttk.Frame(self, style="Card.TFrame", padding=12)
        log_card.pack(fill="both", expand=True)
        ttk.Label(log_card, text="Installation log", style="CardTitle.TLabel").pack(anchor="w")
        self.log = tk.Text(
            log_card,
            height=27,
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
        self._append(f"{APP_NAME} is ready. Start with the requirement check.\n")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.check_button.configure(state=state)
        self.install_button.configure(state=state)

    def _append(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _log(self, text: str) -> None:
        self.after(0, lambda: self._append(text))

    def open_ni_max(self) -> None:
        ni_max = find_ni_max()
        if ni_max is None:
            messagebox.showwarning("NI MAX not found", "NI MAX is not installed yet on this computer.")
            return
        try:
            subprocess.Popen([str(ni_max)], cwd=str(PROJECT_ROOT))
            self._append(f"Opened NI MAX: {ni_max}\n")
        except Exception as exc:
            messagebox.showerror("Cannot open NI MAX", str(exc))

    def check_requirements(self) -> None:
        if self._busy:
            return

        def worker() -> None:
            self.after(0, lambda: self._set_busy(True))
            self._log("\n=== Requirement check ===\n")
            if IS_FROZEN:
                self._log("Runtime: packaged VoltScope Studio executable.\n")
            else:
                self._log(f"Runtime: source/developer mode from {PROJECT_ROOT}\n")

            for label, ok in iter_requirement_status():
                self._log(f"{'PASS' if ok else 'MISS'}: {label}\n")

            self._log(self._driver_report())
            self._log("=== Requirement check finished ===\n")
            self.after(0, lambda: self.confirm_button.configure(state="normal"))
            self.after(0, lambda: self._set_busy(False))

        run_in_thread(worker)

    def install_remaining(self) -> None:
        if self._busy:
            return

        def worker() -> None:
            self.after(0, lambda: self._set_busy(True))
            self._log("\n=== Install / repair workflow ===\n")
            if IS_FROZEN:
                self._log("Packaged mode detected: Python runtime and app modules are already bundled.\n")
            else:
                if not VENV_PYTHON.exists():
                    self._log("Creating .venv...\n")
                    result = run_command(["py", "-m", "venv", ".venv"], PROJECT_ROOT)
                    self._log(result.output)
                    if result.returncode != 0:
                        self._log("ERROR: Could not create .venv. Install Python first, then retry.\n")
                        self.after(0, lambda: self._set_busy(False))
                        return

                py = str(python_executable())
                for args in (
                    [py, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
                    [py, "-m", "pip", "install", "-r", str(REQUIREMENTS)],
                ):
                    self._log(f"Running: {' '.join(args)}\n")
                    result = run_command(args, PROJECT_ROOT)
                    self._log(result.output)
                    if result.returncode != 0:
                        self._log("ERROR: Python dependency installation failed.\n")
                        self.after(0, lambda: self._set_busy(False))
                        return

            if self._nidaqmx_runtime_available():
                self._log("PASS: NI-DAQmx runtime is already reachable.\n")
                self._log("=== Install / repair workflow finished ===\n")
                self.after(0, lambda: self.confirm_button.configure(state="normal"))
                self.after(0, lambda: self._set_busy(False))
                return

            self.after(0, lambda: self.confirm_button.configure(state="normal"))
            self.after(0, self._show_installer_instructions)
            self._launch_ni_installer()
            self._log("Installer helper finished. Run the requirement check again if Windows asked for a reboot.\n")
            self._log("=== Install / repair workflow finished ===\n")
            self.after(0, lambda: self._set_busy(False))

        run_in_thread(worker)

    def _show_installer_instructions(self) -> None:
        messagebox.showinfo(
            "NI installer workflow",
            "VoltScope Studio will launch the NI-DAQmx installer helper.\n\n"
            "Finish the NI Package Manager / NI MAX steps in those installer windows.\n"
            "When they are done, come back here and click 'Confirm NI installation finished'.\n"
            "If Windows requests a reboot, reboot first and then reopen the app.",
        )

    def _launch_ni_installer(self) -> None:
        self._log("NI-DAQmx runtime not reachable. Launching NI installer helper...\n")
        try:
            import nidaqmx._install_daqmx as daqmx_installer

            current = daqmx_installer._get_daqmx_installed_version()
            if current:
                self._log(f"Existing NI-DAQmx registry version detected: {current}\n")
            download_url, version, release, supported_os = daqmx_installer._get_driver_details("Windows")
            if version:
                self._log(f"Installer metadata: NI-DAQmx {version} ({release})\n")
            if supported_os:
                self._log(f"Supported OS list: {', '.join(supported_os)}\n")
            if not download_url:
                raise RuntimeError("NI installer metadata did not provide a download URL.")
            daqmx_installer._install_daqmx_driver_windows_core(download_url)
        except Exception as exc:
            self._log(f"ERROR: Could not launch the NI installer helper: {exc}\n")

    @staticmethod
    def _nidaqmx_runtime_available() -> bool:
        try:
            from nidaqmx.system import System

            _ = System.local().driver_version
            return True
        except Exception:
            return False

    def _driver_report(self) -> str:
        lines = []
        try:
            from nidaqmx.system import System

            system = System.local()
            lines.append(f"PASS: NI-DAQmx runtime version {system.driver_version}\n")
            devices = list(system.devices)
            if not devices:
                lines.append("WARN: NI-DAQmx is installed, but no NI devices are currently detected.\n")
            for device in devices:
                lines.append(f"DEVICE: {device.name} - {device.product_type}\n")
                try:
                    channels = list(device.ai_physical_chans)
                except Exception as exc:
                    lines.append(f"  WARN: Could not list AI channels: {exc}\n")
                    continue
                for channel in channels:
                    lines.append(f"  AI: {channel.name}\n")
        except Exception as exc:
            message = str(exc)
            lines.append(f"MISS: NI-DAQmx runtime is not reachable: {message}\n")
            if "No package metadata was found for nitypes" in message:
                lines.append(
                    "FIX: This packaged build is missing NI Python metadata. "
                    "Use the rebuilt VoltScope Studio package that includes nitypes metadata.\n"
                )

        ni_max = find_ni_max()
        if ni_max:
            lines.append(f"PASS: NI MAX found at {ni_max}\n")
        else:
            lines.append("MISS: NI MAX / Measurement & Automation Explorer was not found.\n")

        ni_pkg = find_ni_package_manager()
        if ni_pkg:
            lines.append(f"PASS: NI Package Manager found at {ni_pkg}\n")
        else:
            lines.append("MISS: NI Package Manager was not found.\n")
        return "".join(lines)
