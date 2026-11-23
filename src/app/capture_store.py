"""Capture saving and indexing for VoltScope Studio."""
from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common import CAPTURES_DIR, DATA_DIR, OUTPUT_DIR, slugify, timestamp_id, unique_slug
from .models import AcquisitionConfig, AcquisitionResult, CaptureChannelInfo, CaptureManifest


@dataclass
class IndexedSignal:
    label: str
    source_kind: str
    column: str
    unit: str
    csv_path: Path
    preview_path: Path | None
    time_column: str = "time_s"
    metadata: dict | None = None


def save_capture(result: AcquisitionResult, config: AcquisitionConfig) -> CaptureManifest:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

    stamp = timestamp_id()
    capture_slug = slugify(result.mode, "capture")
    capture_id = f"{capture_slug}_{stamp}"
    csv_path = DATA_DIR / f"voltscope_{capture_id}.csv"
    capture_dir = CAPTURES_DIR / capture_id
    capture_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame({"time_s": result.time_s})
    channels: list[CaptureChannelInfo] = []
    for column, values in result.series.items():
        frame[column] = values
        preview_path = capture_dir / f"{column}_time_plot.png"
        _save_preview_plot(result.time_s, values, result.labels[column], result.units[column], preview_path)
        channels.append(
            CaptureChannelInfo(
                column=column,
                label=result.labels[column],
                unit=result.units[column],
                signal_type=_signal_type_for_column(config, column),
                preview_path=str(preview_path),
            )
        )
    frame.to_csv(csv_path, index=False)

    display_labels = ", ".join(channel.label for channel in channels[:3])
    if len(channels) > 3:
        display_labels += "..."
    manifest = CaptureManifest(
        capture_id=capture_id,
        display_name=f"{result.mode} - {display_labels}",
        mode=result.mode,
        timestamp=stamp,
        csv_path=str(csv_path),
        time_column="time_s",
        channels=channels,
        metadata=result.metadata | {
            "sample_rate_hz": config.sample_rate_hz,
            "duration_seconds": config.duration_seconds,
        },
    )
    manifest.write_json(capture_dir / "capture_manifest.json")
    return manifest


def _signal_type_for_column(config: AcquisitionConfig, column: str) -> str:
    used: set[str] = set()
    for channel in [channel for channel in config.channels if channel.enabled]:
        slug = unique_slug(channel.label or channel.physical_channel, used)
        if slug == column:
            return channel.signal_type
    return ""


def _save_preview_plot(time_s, values, label: str, unit: str, path: Path) -> None:
    plt.figure(figsize=(6.5, 3.6), dpi=140)
    plt.plot(time_s, values, color="#f0a53a", linewidth=0.95)
    plt.xlabel("Time [s]")
    plt.ylabel(f"{label} [{unit}]")
    plt.title(label)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def index_historical_tests(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR) -> list[IndexedSignal]:
    csv_by_stamp = {}
    for csv_path in data_dir.glob("accelerometer_all_mounted_accelerometers_*.csv"):
        match = re.search(r"(\d{8}_\d{6})", csv_path.name)
        if match:
            csv_by_stamp[match.group(1)] = csv_path

    indexed: list[IndexedSignal] = []
    corrected_new_tests = {
        "time_plot_triaxial_x.png": ("x", "triaxial_x_g", "g"),
        "time_plot_triaxial_y.png": ("y", "triaxial_y_g", "g"),
        "time_plot_monoaxial_10mv_g.png": ("monoaxial", "monoaxial_10mv_g_g", "g"),
        "time_plot_capacitive_3711D1FA20G_SN2411.png": ("capacitive", "capacitive_3711D1FA20G_SN2411_g", "g"),
    }
    for test_dir in sorted(output_dir.glob("test *"), key=_test_number):
        corrected_csv_path = _corrected_new_test_csv(test_dir, data_dir)
        if corrected_csv_path is not None:
            available_columns = _csv_columns(corrected_csv_path)
            for png_name, (axis, column, unit) in corrected_new_tests.items():
                png_path = test_dir / png_name
                if png_path.exists() and column in available_columns:
                    indexed.append(
                        IndexedSignal(
                            label=f"{test_dir.name} {axis}",
                            source_kind="corrected_new_test",
                            column=column,
                            unit=unit,
                            csv_path=corrected_csv_path,
                            preview_path=png_path,
                            metadata={"source_folder": str(test_dir)},
                        )
                    )
            continue

        for png_path in sorted(test_dir.glob("time_plot_all_mounted_accelerometers_*.png")):
            axis_match = re.search(r"_([a-z]+)_(\d{8}_\d{6})\.png$", png_path.name)
            if not axis_match:
                continue
            axis, stamp = axis_match.groups()
            csv_path = csv_by_stamp.get(stamp)
            if csv_path is None:
                continue
            indexed.append(
                IndexedSignal(
                    label=f"{test_dir.name} {axis}",
                    source_kind="historical_test",
                    column=f"{axis}_g",
                    unit="g",
                    csv_path=csv_path,
                    preview_path=png_path,
                )
            )
    return sorted(indexed, key=lambda item: (_test_number_from_label(item.label), _axis_sort_order(item.column), item.label.lower()))


def index_saved_captures(captures_dir: Path = CAPTURES_DIR, data_dir: Path = DATA_DIR) -> list[IndexedSignal]:
    indexed: list[IndexedSignal] = []
    for manifest_path in captures_dir.glob("*/capture_manifest.json"):
        try:
            manifest = CaptureManifest.from_json(manifest_path)
        except Exception:
            continue
        csv_path = Path(manifest.csv_path)
        if not csv_path.exists():
            relocated_csv = data_dir / csv_path.name
            if relocated_csv.exists():
                csv_path = relocated_csv
        for channel in manifest.channels:
            preview_path = Path(channel.preview_path) if channel.preview_path else None
            if preview_path is not None and not preview_path.exists():
                relocated_preview = manifest_path.parent / preview_path.name
                preview_path = relocated_preview if relocated_preview.exists() else None
            indexed.append(
                IndexedSignal(
                    label=f"{manifest.display_name} - {channel.label}",
                    source_kind="capture",
                    column=channel.column,
                    unit=channel.unit,
                    csv_path=csv_path,
                    preview_path=preview_path,
                    time_column=manifest.time_column,
                    metadata={"manifest": manifest.to_dict()},
                )
            )
    return sorted(indexed, key=lambda item: item.label.lower())


def index_csv_signals(data_dir: Path = DATA_DIR) -> list[IndexedSignal]:
    """Index generic CSV files so copied/shared data folders are immediately usable."""
    indexed: list[IndexedSignal] = []
    for csv_path in sorted(data_dir.glob("*.csv"), key=lambda path: path.name.lower()):
        try:
            preview = pd.read_csv(csv_path, nrows=25)
        except Exception:
            continue
        if preview.empty and not len(preview.columns):
            continue
        columns = list(preview.columns)
        time_column = _guess_time_column(columns)
        signal_columns = [column for column in columns if not time_column or column != time_column]
        for column in signal_columns:
            if not _column_looks_numeric(preview[column]):
                continue
            indexed.append(
                IndexedSignal(
                    label=f"{csv_path.stem} {column}",
                    source_kind="generic_csv",
                    column=column,
                    unit=_unit_from_column(column),
                    csv_path=csv_path,
                    preview_path=None,
                    time_column=time_column,
                    metadata={"source_folder": str(data_dir)},
                )
            )
    return indexed


def _test_number(path: Path) -> int:
    match = re.search(r"test\s+(\d+)", path.name, re.IGNORECASE)
    return int(match.group(1)) if match else 9999


def _test_number_from_label(label: str) -> int:
    match = re.search(r"test\s+(\d+)", label, re.IGNORECASE)
    return int(match.group(1)) if match else 9999


def _corrected_new_test_csv(test_dir: Path, data_dir: Path) -> Path | None:
    correction_path = test_dir / "SENSITIVITY_CORRECTION.txt"
    if not correction_path.exists():
        return None
    try:
        for line in correction_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Matching CSV corrected in place:"):
                csv_path = Path(line.split(":", 1)[1].strip())
                if csv_path.exists():
                    return csv_path
                relocated = data_dir / csv_path.name
                return relocated if relocated.exists() else None
    except OSError:
        return None
    return None


def _csv_columns(csv_path: Path) -> set[str]:
    try:
        return set(pd.read_csv(csv_path, nrows=0).columns)
    except Exception:
        return set()


def _guess_time_column(columns: list[str]) -> str:
    if "time_s" in columns:
        return "time_s"
    for column in columns:
        lowered = column.lower()
        if lowered in {"time", "seconds", "t"} or "time" in lowered:
            return column
    return ""


def _column_looks_numeric(series: pd.Series) -> bool:
    try:
        numeric = pd.to_numeric(series.dropna(), errors="coerce")
    except Exception:
        return False
    return bool(len(numeric) == 0 or numeric.notna().mean() >= 0.8)


def _unit_from_column(column: str) -> str:
    lowered = column.lower()
    if lowered.endswith("_g") or "_g_" in lowered or "accel" in lowered:
        return "g"
    if "volt" in lowered or lowered.endswith("_v") or lowered == "v":
        return "V"
    return "value"


def _axis_sort_order(column: str) -> int:
    base = column.removesuffix("_g")
    order = {
        "x": 0,
        "triaxial_x": 0,
        "y": 1,
        "triaxial_y": 1,
        "z": 2,
        "triaxial_z": 2,
        "mono": 3,
        "monoaxial": 3,
        "monoaxial_10mv_g": 3,
        "capacitive_3711D1FA20G_SN2411": 4,
    }
    return order.get(base, 99)
