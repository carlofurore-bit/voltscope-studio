"""User-editable configuration for NI 9234 accelerometer acquisition."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Shared acquisition defaults. Edit these after checking the hardware in NI MAX.
DEFAULT_PROFILE = "all_mounted_accelerometers"
SAMPLE_RATE_HZ = 51200
DURATION_SECONDS = 5
IEPE_CURRENT_AMPS = 0.004
COUPLING = "AC"  # "AC" or "DC"
CSV_PREFIX = "accelerometer"

# Sensor-specific values. Keep channel names synchronized with NI MAX.
SENSOR_PROFILES = {
    "pcb_352c23_s46016": {
        "description": "PCB 352C23 single-axis ICP accelerometer, serial 46016",
        "model": "352C23",
        "serial_number": "46016",
        "channels": ["cDAQ1Mod1/ai3"],
        "axes": ["acceleration"],
        "sensitivity_mv_per_g": 4.44,
        "min_accel_g": -1000.0,
        "max_accel_g": 1000.0,
        "frequency_range_hz": {"acceleration": [10.0, 10000.0]},
        "output_bias_vdc": 8.3,
        "discharge_time_constant_s": 0.4,
        "transverse_sensitivity_percent": 0.6,
        "resonant_frequency_hz": 72600.0,
        "notes": "Calibration certificate sensitivity is 4.44 mV/g at 100 Hz.",
    },
    "pcb_356b21_triaxial": {
        "description": "PCB 356B21 triaxial ICP accelerometer",
        "model": "356B21",
        "serial_number": "",
        "channels": ["cDAQ1Mod1/ai0", "cDAQ1Mod1/ai1", "cDAQ1Mod1/ai2"],
        "axes": ["x", "y", "z"],
        "sensitivity_mv_per_g": 10.0,
        "min_accel_g": -500.0,
        "max_accel_g": 500.0,
        "frequency_range_hz": {"x": [2.0, 7000.0], "y": [2.0, 10000.0], "z": [2.0, 10000.0]},
        "output_bias_vdc": None,
        "discharge_time_constant_s": None,
        "transverse_sensitivity_percent": 5.0,
        "resonant_frequency_hz": 55000.0,
        "notes": "Mounted wiring is x->ai0, y->ai1, z->ai2; adjust only if cable labels differ.",
    },
    "capacitive_3711d1fa20g_sn2411": {
        "description": "Capacitive accelerometer 3711D1FA20G, serial 2411",
        "model": "3711D1FA20G",
        "serial_number": "2411",
        "channels": ["cDAQ1Mod1/ai3"],
        "axes": ["capacitive"],
        "sensitivity_mv_per_g": 99.7,
        "min_accel_g": -50.0,
        "max_accel_g": 50.0,
        "frequency_range_hz": {"capacitive": [0.0, 10000.0]},
        "output_bias_vdc": None,
        "discharge_time_constant_s": None,
        "transverse_sensitivity_percent": None,
        "resonant_frequency_hz": None,
        "notes": "Sensitivity supplied by user: 99.7 mV/g.",
    },
    "all_mounted_accelerometers": {
        "description": "Mounted four-channel engineering-unit accelerometer preset",
        "model": "Four outlet mounted setup",
        "serial_number": "",
        "channels": ["cDAQ1Mod1/ai0", "cDAQ1Mod1/ai1", "cDAQ1Mod1/ai2", "cDAQ1Mod1/ai3"],
        "axes": ["triaxial_x", "triaxial_y", "monoaxial_10mv_g", "capacitive_3711D1FA20G_SN2411"],
        "channel_settings": [
            {
                "axis": "triaxial_x",
                "channel": "cDAQ1Mod1/ai0",
                "sensor_model": "356B21",
                "sensor_serial_number": "",
                "sensitivity_mv_per_g": 4.44,
                "min_accel_g": -500.0,
                "max_accel_g": 500.0,
            },
            {
                "axis": "triaxial_y",
                "channel": "cDAQ1Mod1/ai1",
                "sensor_model": "356B21",
                "sensor_serial_number": "",
                "sensitivity_mv_per_g": 4.44,
                "min_accel_g": -500.0,
                "max_accel_g": 500.0,
            },
            {
                "axis": "monoaxial_10mv_g",
                "channel": "cDAQ1Mod1/ai2",
                "sensor_model": "monoaxial",
                "sensor_serial_number": "",
                "sensitivity_mv_per_g": 10.0,
                "min_accel_g": -500.0,
                "max_accel_g": 500.0,
            },
            {
                "axis": "capacitive_3711D1FA20G_SN2411",
                "channel": "cDAQ1Mod1/ai3",
                "sensor_model": "3711D1FA20G",
                "sensor_serial_number": "2411",
                "signal_type": "voltage_to_g",
                "sensitivity_mv_per_g": 99.7,
                "min_accel_g": -50.0,
                "max_accel_g": 50.0,
                "min_voltage_v": -5.0,
                "max_voltage_v": 5.0,
                "excitation": "external",
            },
        ],
        "frequency_range_hz": {
            "triaxial_x": [2.0, 7000.0],
            "triaxial_y": [2.0, 10000.0],
            "monoaxial_10mv_g": [2.0, 10000.0],
            "capacitive_3711D1FA20G_SN2411": [0.0, 10000.0],
        },
        "notes": (
            "Mounted g preset: ai0=triaxial x at 4.44 mV/g; "
            "ai1=triaxial y at 4.44 mV/g; ai2=monoaxial at 10.0 mV/g; "
            "ai3=capacitive 3711D1FA20G SN 2411 at 99.7 mV/g, acquired as voltage input with external supply and no IEPE current."
        ),
    },
}


def list_profiles() -> list[str]:
    """Return available sensor profile names."""
    return sorted(SENSOR_PROFILES)


def get_profile(profile_name: str | None = None) -> dict:
    """Return a copy of the requested sensor profile with basic validation."""
    name = profile_name or DEFAULT_PROFILE
    if name not in SENSOR_PROFILES:
        available = ", ".join(list_profiles())
        raise ValueError(f"Unknown sensor profile '{name}'. Available profiles: {available}")

    profile = deepcopy(SENSOR_PROFILES[name])
    profile["name"] = name

    channels = profile.get("channels", [])
    axes = profile.get("axes", [])
    channel_settings = profile.get("channel_settings", [])
    if channel_settings:
        channels = [setting["channel"] for setting in channel_settings]
        axes = [setting["axis"] for setting in channel_settings]
        profile["channels"] = channels
        profile["axes"] = axes
    if not channels:
        raise ValueError(f"Profile '{name}' must define at least one NI physical channel.")
    if len(channels) != len(axes):
        raise ValueError(f"Profile '{name}' must have one axis label per physical channel.")
    return profile


# Backward-compatible constants for simple scripts or quick inspection.
_DEFAULT = get_profile(DEFAULT_PROFILE)
_DEFAULT_FIRST_CHANNEL = _DEFAULT.get("channel_settings", [{}])[0]
PHYSICAL_CHANNEL = _DEFAULT["channels"][0]
SENSITIVITY_MV_PER_G = _DEFAULT.get("sensitivity_mv_per_g", _DEFAULT_FIRST_CHANNEL.get("sensitivity_mv_per_g"))
MIN_ACCEL_G = _DEFAULT.get("min_accel_g", _DEFAULT_FIRST_CHANNEL.get("min_accel_g"))
MAX_ACCEL_G = _DEFAULT.get("max_accel_g", _DEFAULT_FIRST_CHANNEL.get("max_accel_g"))
