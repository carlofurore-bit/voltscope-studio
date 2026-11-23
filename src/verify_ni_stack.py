"""Verify the complete NI-DAQmx + NI-9234 + Python stack.

This script distinguishes between:
1. Python nidaqmx package installed.
2. NI-DAQmx driver/runtime installed and reachable.
3. NI hardware detected.
4. Analog input channels detected.
"""
from __future__ import annotations

import sys


def main() -> int:
    print("=== NI-9234 / NI-DAQmx full-stack verification ===")

    try:
        import nidaqmx  # noqa: F401
        from nidaqmx.system import System
    except Exception as exc:
        print("FAIL: Python package 'nidaqmx' is not installed or cannot be imported.")
        print("Fix: activate .venv, then run: python -m pip install nidaqmx")
        print(f"Original error: {exc}")
        return 10

    print("PASS: Python package 'nidaqmx' imports correctly.")

    try:
        system = System.local()
        driver_version = system.driver_version
    except Exception as exc:
        print("FAIL: NI-DAQmx runtime/driver is not reachable.")
        print("Fix: install NI Package Manager + NI-DAQmx from National Instruments, or try:")
        print("     python -m nidaqmx installdriver")
        print(f"Original error: {exc}")
        return 20

    print(f"PASS: NI-DAQmx driver version: {driver_version}")

    try:
        devices = list(system.devices)
    except Exception as exc:
        print("FAIL: Could not query NI devices.")
        print(f"Original error: {exc}")
        return 30

    if not devices:
        print("WARN: NI-DAQmx driver is installed, but no NI devices were detected.")
        print("Check NI MAX, chassis power, USB/Ethernet connection, module seating, and firmware.")
        return 40

    print("PASS: Detected NI devices:")
    ai_count = 0
    for device in devices:
        print(f"- {device.name}: {device.product_type}")
        try:
            channels = list(device.ai_physical_chans)
        except Exception as exc:
            print(f"  Could not list AI channels: {exc}")
            continue
        if channels:
            print("  AI physical channels:")
            for channel in channels:
                print(f"    {channel.name}")
                ai_count += 1

    if ai_count == 0:
        print("WARN: Devices were detected, but no analog input physical channels were listed.")
        print("For NI-9234 acquisition, at least one AI channel such as cDAQ1Mod1/ai0 is expected.")
        return 50

    print("PASS: Full stack appears ready for NI-9234 accelerometer acquisition.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
