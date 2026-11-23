"""Device adapters for VoltScope Studio acquisition modes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from .common import slugify, unique_slug
from .models import AcquisitionConfig, AcquisitionResult, ChannelConfig


def normalize_task_data(data, channel_count: int, sample_count: int) -> np.ndarray:
    array = np.asarray(data, dtype=float)
    if channel_count == 1:
        return array.reshape(1, sample_count)
    if array.shape != (channel_count, sample_count):
        raise RuntimeError(f"Unexpected NI-DAQmx data shape {array.shape}; expected {(channel_count, sample_count)}.")
    return array


class DeviceAdapter(ABC):
    mode_name: str

    @abstractmethod
    def probe_devices(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def validate_config(self, config: AcquisitionConfig) -> None:
        raise NotImplementedError

    @abstractmethod
    def prepare(self, config: AcquisitionConfig) -> None:
        raise NotImplementedError

    @abstractmethod
    def start(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def read(self) -> AcquisitionResult:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


class NIDaqmxAdapterBase(DeviceAdapter):
    def __init__(self):
        self.task = None
        self.config: AcquisitionConfig | None = None
        self.n_samples = 0

    def probe_devices(self) -> list[str]:
        from nidaqmx.system import System

        lines = []
        system = System.local()
        for device in system.devices:
            lines.append(f"{device.name} - {device.product_type}")
            try:
                for channel in device.ai_physical_chans:
                    lines.append(f"  {channel.name}")
            except Exception:
                pass
        return lines

    def validate_config(self, config: AcquisitionConfig) -> None:
        if config.sample_rate_hz <= 0:
            raise ValueError("Sample rate must be greater than zero.")
        if config.duration_seconds <= 0:
            raise ValueError("Duration must be greater than zero.")
        channels = [channel for channel in config.channels if channel.enabled]
        if not channels:
            raise ValueError("Add at least one enabled channel.")
        used_labels: set[str] = set()
        for channel in channels:
            if not channel.physical_channel.strip():
                raise ValueError("Each enabled channel must have a physical channel.")
            label_slug = slugify(channel.label or channel.physical_channel)
            if label_slug in used_labels:
                raise ValueError(f"Channel label '{channel.label}' is duplicated after sanitizing. Use unique labels.")
            used_labels.add(label_slug)

    def start(self) -> None:
        if self.task is None:
            raise RuntimeError("Adapter is not prepared.")
        self.task.start()

    def close(self) -> None:
        if self.task is not None:
            try:
                self.task.close()
            except Exception:
                pass
        self.task = None
        self.config = None
        self.n_samples = 0

    @staticmethod
    def _series_keys(channels: list[ChannelConfig]) -> dict[str, tuple[str, str]]:
        used: set[str] = set()
        mapping = {}
        for channel in channels:
            column = unique_slug(channel.label or channel.physical_channel, used)
            mapping[column] = (channel.label or column, channel.unit or "")
        return mapping


class NIDaqmxAccelerometerAdapter(NIDaqmxAdapterBase):
    mode_name = "NI Accelerometer / IEPE"

    def prepare(self, config: AcquisitionConfig) -> None:
        self.close()
        self.validate_config(config)

        import nidaqmx
        from nidaqmx.constants import AccelSensitivityUnits, AccelUnits, AcquisitionType, Coupling, ExcitationSource, TaskMode

        task = nidaqmx.Task()
        enabled_channels = [channel for channel in config.channels if channel.enabled]
        for channel in enabled_channels:
            ni_channel = task.ai_channels.add_ai_accel_chan(
                physical_channel=channel.physical_channel,
                min_val=channel.min_value,
                max_val=channel.max_value,
                units=AccelUnits.G,
                sensitivity=channel.sensitivity_or_scale,
                sensitivity_units=AccelSensitivityUnits.MILLIVOLTS_PER_G,
                current_excit_source=ExcitationSource.INTERNAL,
                current_excit_val=config.iepe_current_amps,
            )
            ni_channel.ai_coupling = Coupling.AC if config.coupling.upper() == "AC" else Coupling.DC

        self.n_samples = int(round(config.sample_rate_hz * config.duration_seconds))
        if self.n_samples < 1:
            raise ValueError("Acquisition duration is too short for the selected sample rate.")
        task.timing.cfg_samp_clk_timing(
            rate=config.sample_rate_hz,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=self.n_samples,
        )
        try:
            task.control(TaskMode.TASK_COMMIT)
        except Exception:
            pass

        self.task = task
        self.config = config

    def read(self) -> AcquisitionResult:
        if self.task is None or self.config is None:
            raise RuntimeError("Adapter is not prepared.")
        enabled_channels = [channel for channel in self.config.channels if channel.enabled]
        raw = self.task.read(number_of_samples_per_channel=self.n_samples, timeout=self.config.duration_seconds + 10)
        self.task.stop()
        data = normalize_task_data(raw, len(enabled_channels), self.n_samples)
        time_s = np.arange(self.n_samples) / self.config.sample_rate_hz
        keys = self._series_keys(enabled_channels)
        series = {}
        labels = {}
        units = {}
        for values, (column, (label, unit)) in zip(data, keys.items()):
            series[column] = values
            labels[column] = label
            units[column] = unit or "g"
        return AcquisitionResult(
            time_s=time_s,
            series=series,
            labels=labels,
            units=units,
            mode=self.mode_name,
            metadata={
                "requested_duration_seconds": self.config.duration_seconds,
                "sample_clock_duration_seconds": self.n_samples / self.config.sample_rate_hz,
                "sample_count": self.n_samples,
            },
        )


class NIDaqmxVoltageAdapter(NIDaqmxAdapterBase):
    mode_name = "NI Voltage Input"

    def prepare(self, config: AcquisitionConfig) -> None:
        self.close()
        self.validate_config(config)

        import nidaqmx
        from nidaqmx.constants import AcquisitionType, Coupling, ExcitationSource, ExcitationVoltageOrCurrent, TaskMode

        task = nidaqmx.Task()
        enabled_channels = [channel for channel in config.channels if channel.enabled]
        for channel in enabled_channels:
            ni_channel = task.ai_channels.add_ai_voltage_chan(
                physical_channel=channel.physical_channel,
                min_val=channel.min_value,
                max_val=channel.max_value,
            )
            ni_channel.ai_coupling = Coupling.AC if config.coupling.upper() == "AC" else Coupling.DC
            if config.iepe_current_amps > 0:
                try:
                    ni_channel.ai_excit_src = ExcitationSource.INTERNAL
                    ni_channel.ai_excit_voltage_or_current = ExcitationVoltageOrCurrent.USE_CURRENT
                    ni_channel.ai_excit_val = config.iepe_current_amps
                except Exception as exc:
                    task.close()
                    raise RuntimeError(
                        "Could not enable IEPE/current excitation for raw voltage acquisition. "
                        "If this is not an IEPE sensor/input, set IEPE current to 0 A and check setup again."
                    ) from exc

        self.n_samples = int(round(config.sample_rate_hz * config.duration_seconds))
        if self.n_samples < 1:
            raise ValueError("Acquisition duration is too short for the selected sample rate.")
        task.timing.cfg_samp_clk_timing(
            rate=config.sample_rate_hz,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=self.n_samples,
        )
        try:
            task.control(TaskMode.TASK_COMMIT)
        except Exception:
            pass

        self.task = task
        self.config = config

    def read(self) -> AcquisitionResult:
        if self.task is None or self.config is None:
            raise RuntimeError("Adapter is not prepared.")
        enabled_channels = [channel for channel in self.config.channels if channel.enabled]
        raw = self.task.read(number_of_samples_per_channel=self.n_samples, timeout=self.config.duration_seconds + 10)
        self.task.stop()
        data = normalize_task_data(raw, len(enabled_channels), self.n_samples)
        time_s = np.arange(self.n_samples) / self.config.sample_rate_hz
        keys = self._series_keys(enabled_channels)
        series = {}
        labels = {}
        units = {}
        for channel, values, (column, (label, unit)) in zip(enabled_channels, data, keys.items()):
            converted = values * channel.sensitivity_or_scale + channel.offset
            series[column] = converted
            labels[column] = label
            units[column] = unit or "V"
        return AcquisitionResult(
            time_s=time_s,
            series=series,
            labels=labels,
            units=units,
            mode=self.mode_name,
            metadata={
                "requested_duration_seconds": self.config.duration_seconds,
                "sample_clock_duration_seconds": self.n_samples / self.config.sample_rate_hz,
                "sample_count": self.n_samples,
            },
        )


class CsvVoltageImportAdapter(DeviceAdapter):
    mode_name = "Imported Voltage CSV"

    def __init__(self):
        self.config: AcquisitionConfig | None = None

    def probe_devices(self) -> list[str]:
        return []

    def validate_config(self, config: AcquisitionConfig) -> None:
        csv_path = Path(config.import_csv_path)
        if not csv_path.exists():
            raise ValueError("Select a source CSV file for imported voltage mode.")
        if config.import_sample_rate_hz <= 0:
            raise ValueError("Fallback sample rate must be greater than zero.")
        channels = [channel for channel in config.channels if channel.enabled]
        if not channels:
            raise ValueError("Add at least one enabled imported signal.")
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        if config.import_time_column and config.import_time_column not in header:
            raise ValueError(f"Time column '{config.import_time_column}' is not present in the selected CSV.")
        for channel in channels:
            if channel.physical_channel not in header:
                raise ValueError(f"Source column '{channel.physical_channel}' was not found in the selected CSV.")

    def prepare(self, config: AcquisitionConfig) -> None:
        self.validate_config(config)
        self.config = config

    def start(self) -> None:
        return

    def read(self) -> AcquisitionResult:
        if self.config is None:
            raise RuntimeError("Adapter is not prepared.")

        csv_path = Path(self.config.import_csv_path)
        enabled_channels = [channel for channel in self.config.channels if channel.enabled]
        columns = [channel.physical_channel for channel in enabled_channels]
        usecols = columns.copy()
        if self.config.import_time_column:
            usecols.append(self.config.import_time_column)
        df = pd.read_csv(csv_path, usecols=list(dict.fromkeys(usecols)))

        if self.config.import_time_column:
            time_s = df[self.config.import_time_column].to_numpy(dtype=float)
        else:
            time_s = np.arange(len(df), dtype=float) / self.config.import_sample_rate_hz

        if self.config.duration_seconds > 0 and len(time_s) > 1:
            mask = time_s <= (time_s[0] + self.config.duration_seconds)
            df = df.loc[mask]
            time_s = time_s[mask]

        keys = NIDaqmxAdapterBase._series_keys(enabled_channels)
        series = {}
        labels = {}
        units = {}
        for channel, (column, (label, unit)) in zip(enabled_channels, keys.items()):
            raw = df[channel.physical_channel].to_numpy(dtype=float)
            series[column] = raw * channel.sensitivity_or_scale + channel.offset
            labels[column] = label
            units[column] = unit or "V"
        return AcquisitionResult(
            time_s=time_s,
            series=series,
            labels=labels,
            units=units,
            mode=self.mode_name,
            metadata={"source_csv": str(csv_path), "time_column": self.config.import_time_column},
        )

    def close(self) -> None:
        self.config = None


def adapter_for_mode(mode_name: str) -> DeviceAdapter:
    if mode_name == NIDaqmxAccelerometerAdapter.mode_name:
        return NIDaqmxAccelerometerAdapter()
    if mode_name == NIDaqmxVoltageAdapter.mode_name:
        return NIDaqmxVoltageAdapter()
    if mode_name == CsvVoltageImportAdapter.mode_name:
        return CsvVoltageImportAdapter()
    raise ValueError(f"Unsupported acquisition mode: {mode_name}")
