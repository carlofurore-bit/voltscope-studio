"""Shared helpers and runtime detection for VoltScope Studio."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
import re
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable


APP_NAME = "VoltScope Studio"
APP_SUBTITLE = "Industrial lab acquisition and analysis for NI and voltage-based sensors"
IS_FROZEN = getattr(sys, "frozen", False)
EXE_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else None
SOURCE_ROOT = Path(__file__).resolve().parents[2]


def discover_project_root() -> Path:
    """Locate the real project root for source and packaged app modes."""
    env_root = os.environ.get("VOLTSCOPE_PROJECT_ROOT")
    if env_root and Path(env_root).exists():
        return Path(env_root).resolve()

    if IS_FROZEN and EXE_DIR is not None:
        marker = EXE_DIR / "project_root.txt"
        if marker.exists():
            try:
                raw_candidate = Path(marker.read_text(encoding="utf-8").strip())
                candidate = raw_candidate if raw_candidate.is_absolute() else (EXE_DIR / raw_candidate)
                if candidate.exists():
                    return candidate.resolve()
            except OSError:
                pass

    candidates = []
    if EXE_DIR is not None:
        candidates.extend([EXE_DIR, EXE_DIR.parent, EXE_DIR.parent.parent, Path.cwd()])
    candidates.extend([SOURCE_ROOT, SOURCE_ROOT.parent, Path.cwd()])

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "data").exists() and (resolved / "output").exists():
            return resolved
    if IS_FROZEN and EXE_DIR is not None:
        return EXE_DIR
    return SOURCE_ROOT


PROJECT_ROOT = discover_project_root()
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
CAPTURES_DIR = OUTPUT_DIR / "captures"
ASSETS_DIR = PROJECT_ROOT / "assets"
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


REQUIRED_IMPORTS = [
    ("nidaqmx", "nidaqmx"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("pandas", "pandas"),
    ("pyyaml", "yaml"),
    ("rich", "rich"),
    ("tqdm", "tqdm"),
    ("pillow", "PIL"),
]


@dataclass
class CommandResult:
    returncode: int
    output: str


def run_in_thread(target: Callable[[], None]) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def run_command(args: list[str], cwd: Path = PROJECT_ROOT) -> CommandResult:
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=False,
    )
    return CommandResult(proc.returncode, proc.stdout)


def python_executable() -> Path:
    if IS_FROZEN:
        return Path(sys.executable)
    return VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)


def import_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def find_ni_max() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\National Instruments\MAX\NIMax.exe"),
        Path(r"C:\Program Files\National Instruments\MAX\NIMax.exe"),
    ]
    return next((path for path in candidates if path.exists()), None)


def find_ni_package_manager() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\National Instruments\NI Package Manager\NIPackageManager.exe"),
        Path(r"C:\Program Files\National Instruments\NI Package Manager\nipkg.exe"),
        Path(r"C:\Program Files (x86)\National Instruments\NI Package Manager\NIPackageManager.exe"),
    ]
    return next((path for path in candidates if path.exists()), None)


def iter_requirement_status() -> Iterable[tuple[str, bool]]:
    if IS_FROZEN:
        yield ("Bundled VoltScope Studio runtime", True)
        for label, _module_name in REQUIRED_IMPORTS:
            yield (f"Bundled Python module: {label}", True)
    else:
        yield ("Python executable", python_executable().exists())
        yield (".venv environment", VENV_PYTHON.exists())
        for label, module_name in REQUIRED_IMPORTS:
            yield (f"Python module: {label}", import_available(module_name))
    yield ("NI Package Manager", find_ni_package_manager() is not None)
    yield ("NI MAX / Measurement & Automation Explorer", find_ni_max() is not None)


def timestamp_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def slugify(value: str, fallback: str = "signal") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or fallback


def unique_slug(base: str, used: set[str]) -> str:
    candidate = slugify(base)
    if candidate not in used:
        used.add(candidate)
        return candidate
    index = 2
    while f"{candidate}_{index}" in used:
        index += 1
    final = f"{candidate}_{index}"
    used.add(final)
    return final


def find_asset(name: str) -> Path | None:
    candidates = []
    if IS_FROZEN and EXE_DIR is not None:
        candidates.extend([EXE_DIR / "assets" / name, EXE_DIR / name])
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "assets" / name)
    candidates.extend([ASSETS_DIR / name, SOURCE_ROOT / "assets" / name])
    return next((path for path in candidates if path.exists()), None)


def file_uri(path: Path) -> str:
    return path.resolve().as_uri()
