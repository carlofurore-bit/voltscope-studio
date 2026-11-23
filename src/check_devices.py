"""Check NI-DAQmx installation, connected devices, and configured profiles."""

from config import get_profile, list_profiles

def main() -> None:
    try:
        import nidaqmx
        from nidaqmx.system import System
    except Exception as exc:
        print("Could not import nidaqmx.")
        print("Install the Python package inside the virtual environment:")
        print("  python -m pip install nidaqmx")
        print(f"Original error: {exc}")
        return

    try:
        system = System.local()
        print("NI-DAQmx driver version:", system.driver_version)
        devices = list(system.devices)
    except Exception as exc:
        print("Could not access NI-DAQmx runtime.")
        print("Make sure the NI-DAQmx driver is installed and the device is visible in NI MAX.")
        print(f"Original error: {exc}")
        return

    if not devices:
        print("No NI devices detected.")
        print("Open NI MAX and verify that the cDAQ chassis and NI 9234 module are present.")
        return

    detected_ai_channels = set()

    print("Detected NI devices:")
    for device in devices:
        print(f"- {device.name}: {device.product_type}")
        try:
            channels = list(device.ai_physical_chans)
            if channels:
                print("  AI channels:")
                for channel in channels:
                    print(f"    {channel.name}")
                    detected_ai_channels.add(channel.name)
        except Exception:
            pass

    print("\nConfigured sensor profiles:")
    for profile_name in list_profiles():
        profile = get_profile(profile_name)
        print(f"- {profile_name}: {profile['description']}")
        for axis, channel in zip(profile["axes"], profile["channels"]):
            status = "found" if channel in detected_ai_channels else "not detected"
            print(f"  {axis}: {channel} ({status})")

    missing = [
        channel
        for profile_name in list_profiles()
        for channel in get_profile(profile_name)["channels"]
        if channel not in detected_ai_channels
    ]
    if missing:
        print("\nSome configured channels were not listed by NI-DAQmx.")
        print("Open NI MAX and update src\\config.py if the real names are Dev1/ai0 or another cDAQ slot.")

if __name__ == "__main__":
    main()
