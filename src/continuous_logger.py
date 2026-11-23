"""Starter continuous logger for NI 9234 accelerometer data.

Use carefully. Test finite acquisition first before unattended logging.
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from acquire_accelerometer import configure_accel_task, csv_column_for_axis, normalize_task_data
from config import CSV_PREFIX, DATA_DIR, SAMPLE_RATE_HZ, get_profile, list_profiles

CHUNK_SECONDS = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuously log NI 9234 accelerometer CSV chunks.")
    parser.add_argument(
        "--profile",
        default=None,
        choices=list_profiles(),
        help="Sensor profile from src/config.py. Defaults to DEFAULT_PROFILE.",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=CHUNK_SECONDS,
        help="Seconds per CSV chunk. Keep this modest to avoid data loss during tests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.chunk_seconds <= 0:
        raise ValueError("--chunk-seconds must be positive.")

    profile = get_profile(args.profile)

    import nidaqmx
    from nidaqmx.constants import (
        AccelSensitivityUnits,
        AccelUnits,
        AcquisitionType,
        Coupling,
        ExcitationSource,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunk_samples = int(SAMPLE_RATE_HZ * args.chunk_seconds)
    chunk_index = 0

    print("Starting continuous logger. Press Ctrl+C to stop.")
    print("Test finite acquisition first, then test this carefully before long unattended measurements.")
    print(f"Profile: {profile['name']} ({profile['description']})")
    print(f"Channels: {', '.join(profile['channels'])}")
    print(f"Chunk length: {args.chunk_seconds} s ({chunk_samples} samples/channel)")

    with nidaqmx.Task() as task:
        configure_accel_task(
            task,
            profile,
            (AccelSensitivityUnits, AccelUnits, Coupling, ExcitationSource),
        )
        task.timing.cfg_samp_clk_timing(
            rate=SAMPLE_RATE_HZ,
            sample_mode=AcquisitionType.CONTINUOUS,
            samps_per_chan=chunk_samples,
        )
        task.start()

        try:
            while True:
                data = task.read(number_of_samples_per_channel=chunk_samples, timeout=args.chunk_seconds + 5)
                data_by_channel = normalize_task_data(data, len(profile["channels"]), chunk_samples)
                time_s = np.arange(chunk_samples) / SAMPLE_RATE_HZ + chunk_index * args.chunk_seconds
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = DATA_DIR / f"{CSV_PREFIX}_{profile['name']}_chunk_{stamp}_{chunk_index:06d}.csv"

                columns = {"time_s": time_s}
                for axis, values in zip(profile["axes"], data_by_channel):
                    columns[csv_column_for_axis(axis)] = values
                pd.DataFrame(columns).to_csv(path, index=False)

                print(f"Saved {path}")
                chunk_index += 1
        except KeyboardInterrupt:
            print("Stopping logger.")
        finally:
            task.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
