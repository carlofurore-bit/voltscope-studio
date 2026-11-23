"""Data models shared across VoltScope Studio modules."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ChannelConfig:
    label: str
    physical_channel: str
    signal_type: str
    sensitivity_or_scale: float
    offset: float
    unit: str
    min_value: float
    max_value: float
    enabled: bool = True


@dataclass
class AcquisitionConfig:
    mode: str
    sample_rate_hz: float
    duration_seconds: float
    iepe_current_amps: float
    coupling: str
    channels: list[ChannelConfig]
    import_csv_path: str = ""
    import_time_column: str = "time_s"
    import_sample_rate_hz: float = 51200.0


@dataclass
class AcquisitionResult:
    time_s: np.ndarray
    series: dict[str, np.ndarray]
    labels: dict[str, str]
    units: dict[str, str]
    mode: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaptureChannelInfo:
    column: str
    label: str
    unit: str
    signal_type: str
    preview_path: str


@dataclass
class CaptureManifest:
    capture_id: str
    display_name: str
    mode: str
    timestamp: str
    csv_path: str
    time_column: str
    channels: list[CaptureChannelInfo]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["channels"] = [asdict(channel) for channel in self.channels]
        return data

    def write_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "CaptureManifest":
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["channels"] = [CaptureChannelInfo(**channel) for channel in raw.get("channels", [])]
        return cls(**raw)
