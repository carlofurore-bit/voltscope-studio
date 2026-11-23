"""Acquire finite accelerometer data from NI 9234 channels and save CSV/plots."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    COUPLING,
    CSV_PREFIX,
    DATA_DIR,
    DURATION_SECONDS,
    IEPE_CURRENT_AMPS,
    OUTPUT_DIR,
    SAMPLE_RATE_HZ,
    get_profile,
    list_profiles,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Acquire finite NI 9234 accelerometer data.")
    parser.add_argument(
        "--profile",
        default=None,
        choices=list_profiles(),
        help="Sensor profile from src/config.py. Defaults to DEFAULT_PROFILE.",
    )
    parser.add_argument(
        "--duration-seconds",
        "--duration",
        type=float,
        default=None,
        help="Acquisition duration in seconds. Defaults to DURATION_SECONDS from src/config.py.",
    )
    parser.add_argument(
        "--arm-and-wait",
        action="store_true",
        help="Configure and commit the NI task first, then wait for Enter before starting acquisition.",
    )
    return parser.parse_args()


def configure_accel_task(task, profile, nidaqmx_constants) -> None:
    accel_sensitivity_units, accel_units, coupling, excitation_source = nidaqmx_constants

    for setting in channel_settings(profile):
        if setting.get("signal_type") == "voltage_to_g":
            sensitivity_v_per_g = setting["sensitivity_mv_per_g"] / 1000.0
            min_voltage = setting.get("min_voltage_v", setting["min_accel_g"] * sensitivity_v_per_g)
            max_voltage = setting.get("max_voltage_v", setting["max_accel_g"] * sensitivity_v_per_g)
            channel = task.ai_channels.add_ai_voltage_chan(
                physical_channel=setting["channel"],
                min_val=min_voltage,
                max_val=max_voltage,
            )
        else:
            channel = task.ai_channels.add_ai_accel_chan(
                physical_channel=setting["channel"],
                min_val=setting["min_accel_g"],
                max_val=setting["max_accel_g"],
                units=accel_units.G,
                sensitivity=setting["sensitivity_mv_per_g"],
                sensitivity_units=accel_sensitivity_units.MILLIVOLTS_PER_G,
                current_excit_source=excitation_source.INTERNAL,
                current_excit_val=IEPE_CURRENT_AMPS,
            )

        if COUPLING.upper() == "AC":
            channel.ai_coupling = coupling.AC
        elif COUPLING.upper() == "DC":
            channel.ai_coupling = coupling.DC
        else:
            raise ValueError("COUPLING must be 'AC' or 'DC'.")


def channel_settings(profile: dict) -> list[dict]:
    """Return per-channel acquisition settings, supporting mixed sensors in one task."""
    if profile.get("channel_settings"):
        return profile["channel_settings"]

    return [
        {
            "axis": axis,
            "channel": channel,
            "sensitivity_mv_per_g": profile["sensitivity_mv_per_g"],
            "min_accel_g": profile["min_accel_g"],
            "max_accel_g": profile["max_accel_g"],
        }
        for axis, channel in zip(profile["axes"], profile["channels"])
    ]


def detected_ni9234_channels() -> list[str]:
    try:
        from nidaqmx.system import System
    except Exception:
        return []
    try:
        devices = list(System.local().devices)
    except Exception:
        return []
    preferred = [device for device in devices if "9234" in str(getattr(device, "product_type", ""))]
    for device in preferred or devices:
        try:
            channels = sorted([channel.name for channel in device.ai_physical_chans], key=lambda name: int(name.rsplit("ai", 1)[-1]))
        except Exception:
            continue
        if channels:
            return channels
    return []


def apply_detected_channels(profile: dict) -> dict:
    """Use the connected NI 9234 physical channel names when available."""
    settings = channel_settings(profile)
    detected = detected_ni9234_channels()
    if len(detected) < len(settings):
        return profile
    for setting, channel_name in zip(settings, detected, strict=False):
        setting["channel"] = channel_name
    profile["channels"] = [setting["channel"] for setting in settings]
    return profile


def normalize_task_data(data, channel_count: int, sample_count: int) -> np.ndarray:
    """Return data shaped as (channel_count, sample_count)."""
    array = np.asarray(data, dtype=float)
    if channel_count == 1:
        return array.reshape(1, sample_count)
    if array.shape != (channel_count, sample_count):
        raise RuntimeError(f"Unexpected NI-DAQmx data shape {array.shape}; expected {(channel_count, sample_count)}.")
    return array


def convert_voltage_to_g(data_by_channel: np.ndarray, profile: dict) -> np.ndarray:
    converted = data_by_channel.copy()
    for index, setting in enumerate(channel_settings(profile)):
        if setting.get("signal_type") != "voltage_to_g":
            continue
        sensitivity_v_per_g = setting["sensitivity_mv_per_g"] / 1000.0
        if sensitivity_v_per_g <= 0:
            raise ValueError(f"Invalid voltage-to-g sensitivity for {setting['axis']}.")
        converted[index] = converted[index] / sensitivity_v_per_g
    return converted


def acquire(profile: dict, duration_seconds: float, arm_and_wait: bool = False) -> tuple[np.ndarray, np.ndarray]:
    try:
        import nidaqmx
        from nidaqmx.constants import (
            AccelSensitivityUnits,
            AccelUnits,
            AcquisitionType,
            Coupling,
            ExcitationSource,
            TaskMode,
        )
    except Exception as exc:
        raise RuntimeError("Could not import nidaqmx. Activate .venv and install requirements.txt.") from exc

    n_samples = int(round(SAMPLE_RATE_HZ * duration_seconds))
    if n_samples < 1:
        raise ValueError("Acquisition duration is too short for the configured sample rate.")

    with nidaqmx.Task() as task:
        configure_accel_task(
            task,
            profile,
            (AccelSensitivityUnits, AccelUnits, Coupling, ExcitationSource),
        )
        task.timing.cfg_samp_clk_timing(
            rate=SAMPLE_RATE_HZ,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=n_samples,
        )
        try:
            task.control(TaskMode.TASK_COMMIT)
        except Exception as exc:
            if arm_and_wait:
                raise RuntimeError(
                    "Could not arm the NI task before Enter. The NI device is probably reserved by another task. "
                    "Close VoltScope Studio or press Release Setup there, then run this command again."
                ) from exc

        if arm_and_wait:
            print("")
            print("READY: NI task is configured and committed.")
            print("Press ENTER to START acquisition now.")
            input()
            click_time = time.perf_counter()
            task.start()
            start_delay_ms = (time.perf_counter() - click_time) * 1000.0
            print(f"START issued after Enter: {start_delay_ms:.3f} ms")

        print(f"ACQUIRING: {duration_seconds:.8g} s, {n_samples} samples/channel...")
        read_start = time.perf_counter()
        data = task.read(number_of_samples_per_channel=n_samples, timeout=duration_seconds + 10)
        read_elapsed = time.perf_counter() - read_start
        print(f"OK: acquisition finished in {read_elapsed:.3f} s. Saving files now...")
        sys.stdout.flush()

    time_s = np.arange(n_samples) / SAMPLE_RATE_HZ
    raw_data = normalize_task_data(data, len(profile["channels"]), n_samples)
    return time_s, convert_voltage_to_g(raw_data, profile)


def csv_column_for_axis(axis: str) -> str:
    return "acceleration_g" if axis == "acceleration" else f"{axis}_g"


def save_outputs(time_s: np.ndarray, data_by_channel: np.ndarray, profile: dict) -> tuple[Path, list[Path]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = DATA_DIR / f"{CSV_PREFIX}_{profile['name']}_{stamp}.csv"
    graph_dir = OUTPUT_DIR / f"{profile['name']}_{stamp}"
    graph_dir.mkdir(parents=True, exist_ok=True)
    plot_paths: list[Path] = []

    columns = {"time_s": time_s}
    for axis, values in zip(profile["axes"], data_by_channel):
        columns[csv_column_for_axis(axis)] = values
    pd.DataFrame(columns).to_csv(csv_path, index=False)

    for axis, values in zip(profile["axes"], data_by_channel):
        axis_label = "Acceleration" if axis == "acceleration" else axis.upper()
        plot_path = graph_dir / f"time_plot_{axis}.png"
        plt.figure()
        plt.plot(time_s, values)
        plt.xlabel("Time [s]")
        plt.ylabel("Acceleration [g]")
        plt.title(f"{axis_label} Acceleration")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()
        plot_paths.append(plot_path)

    manifest_path = graph_dir / "README.txt"
    manifest_path.write_text(
        "\n".join(
            [
                f"VoltScope command acquisition: {profile['name']}",
                f"Timestamp: {stamp}",
                f"CSV data: {csv_path}",
                "Graphs:",
                *[f"- {path.name}" for path in plot_paths],
                "",
            ]
        ),
        encoding="utf-8",
    )

    return csv_path, plot_paths


def main() -> int:
    args = parse_args()
    profile = apply_detected_channels(get_profile(args.profile))
    duration_seconds = args.duration_seconds if args.duration_seconds is not None else DURATION_SECONDS
    if duration_seconds <= 0:
        print("Acquisition duration must be greater than zero seconds.")
        return 2

    print(f"Using profile: {profile['name']} ({profile['description']})")
    print(f"Physical channels: {', '.join(profile['channels'])}")
    print(f"Axes: {', '.join(profile['axes'])}")
    print("Channel settings:")
    for setting in channel_settings(profile):
        print(
            f"  {setting['axis']}: {setting['channel']}, "
            f"{setting['sensitivity_mv_per_g']} mV/g, "
            f"{setting['min_accel_g']} to {setting['max_accel_g']} g, "
            f"signal_type={setting.get('signal_type', 'acceleration')}"
        )
    print(f"Sample rate: {SAMPLE_RATE_HZ} Hz")
    print(f"Duration: {duration_seconds} s")

    try:
        time_s, data = acquire(profile, duration_seconds, arm_and_wait=args.arm_and_wait)
        print("Saving CSV and PNG plots...")
        csv_path, plot_paths = save_outputs(time_s, data, profile)
    except Exception as exc:
        print("Acquisition failed.")
        print(f"Error: {exc}")
        print("\nChecklist:")
        print("- Is NI-DAQmx installed?")
        print("- Is the device visible in NI MAX?")
        print("- Are the profile physical channels correct, e.g. cDAQ1Mod1/ai0 or Dev1/ai0?")
        print("- Is IEPE required and enabled?")
        print("- Is accelerometer sensitivity correct?")
        print("- Is the sensor connected to the expected axis/channel?")
        print("- Is the input range too small?")
        return 1

    print(f"Saved CSV: {csv_path}")
    for plot_path in plot_paths:
        print(f"Saved plot: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
