"""Analyze logged accelerometer CSV data, including single-axis and triaxial files."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_DIR, OUTPUT_DIR, SAMPLE_RATE_HZ
from signal_utils import (
    compute_crest_factor,
    compute_fft,
    compute_peak,
    compute_peak_to_peak,
    compute_rms,
    compute_welch_psd,
    dominant_frequency,
)


def newest_csv() -> Path:
    files = sorted(DATA_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")
    return files[0]


def acceleration_columns(df: pd.DataFrame) -> list[str]:
    columns = [column for column in df.columns if column == "acceleration_g" or column.endswith("_g")]
    if not columns:
        raise ValueError("CSV must contain 'acceleration_g' or axis columns like 'x_g', 'y_g', 'z_g'.")
    return columns


def axis_name(column: str) -> str:
    return "acceleration" if column == "acceleration_g" else column.removesuffix("_g")


def save_plot(x, y, xlabel: str, ylabel: str, title: str, path: Path, semilogy: bool = False) -> None:
    plt.figure()
    if semilogy:
        plt.semilogy(x, y)
    else:
        plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def sample_rate_from_time(time_s) -> float:
    if len(time_s) > 1:
        return float(1.0 / (time_s[1] - time_s[0]))
    return float(SAMPLE_RATE_HZ)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_csv()
    df = pd.read_csv(csv_path)

    if "time_s" not in df:
        raise ValueError("CSV must contain a 'time_s' column.")

    time_s = df["time_s"].to_numpy()
    fs = sample_rate_from_time(time_s)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    source_stem = csv_path.stem

    metrics_rows = []
    saved_paths: list[Path] = []

    for column in acceleration_columns(df):
        axis = axis_name(column)
        acc_g = df[column].to_numpy(dtype=float)

        time_plot = OUTPUT_DIR / f"analysis_time_plot_{source_stem}_{axis}_{stamp}.png"
        fft_plot = OUTPUT_DIR / f"fft_plot_{source_stem}_{axis}_{stamp}.png"
        psd_plot = OUTPUT_DIR / f"psd_plot_{source_stem}_{axis}_{stamp}.png"

        save_plot(time_s, acc_g, "Time [s]", "Acceleration [g]", f"{axis.upper()} Acceleration vs Time", time_plot)

        f_fft, a_fft = compute_fft(acc_g, fs)
        save_plot(f_fft, a_fft, "Frequency [Hz]", "Amplitude [g]", f"{axis.upper()} FFT Amplitude Spectrum", fft_plot)

        f_psd, pxx = compute_welch_psd(acc_g, fs)
        save_plot(f_psd, pxx, "Frequency [Hz]", "PSD [g^2/Hz]", f"{axis.upper()} Welch PSD", psd_plot, semilogy=True)

        saved_paths.extend([time_plot, fft_plot, psd_plot])
        metrics_rows.append(
            {
                "source_csv": str(csv_path),
                "axis": axis,
                "column": column,
                "sample_rate_hz": fs,
                "mean_g": float(acc_g.mean()),
                "peak_g": compute_peak(acc_g),
                "peak_to_peak_g": compute_peak_to_peak(acc_g),
                "rms_g": compute_rms(acc_g),
                "crest_factor": compute_crest_factor(acc_g),
                "dominant_frequency_hz": dominant_frequency(acc_g, fs),
            }
        )

    metrics_csv = OUTPUT_DIR / f"metrics_{source_stem}_{stamp}.csv"
    metrics_json = OUTPUT_DIR / f"metrics_{source_stem}_{stamp}.json"
    pd.DataFrame(metrics_rows).to_csv(metrics_csv, index=False)
    metrics_json.write_text(json.dumps(metrics_rows, indent=2), encoding="utf-8")

    print("Analysis complete.")
    print(f"Source CSV: {csv_path}")
    for path in saved_paths:
        print(f"Saved: {path}")
    print(f"Saved: {metrics_csv}")
    print(f"Saved: {metrics_json}")
    print("\nMetrics:")
    for row in metrics_rows:
        print(
            f"  {row['axis']}: rms={row['rms_g']:.6g} g, "
            f"peak={row['peak_g']:.6g} g, dominant={row['dominant_frequency_hz']:.6g} Hz"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
