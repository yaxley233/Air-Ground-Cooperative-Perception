"""Strict configuration for the two supported 3D LiDAR branches."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


_EXPECTED_KEYS = frozenset({"uav_lidar_enabled", "ugv_lidar_enabled"})


@dataclass(frozen=True, slots=True)
class LidarSwitches:
    """Independent switches for the UAV and UGV standard 3D LiDAR branches."""

    uav_lidar_enabled: bool
    ugv_lidar_enabled: bool

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "LidarSwitches":
        keys = frozenset(values)
        missing = _EXPECTED_KEYS - keys
        extra = keys - _EXPECTED_KEYS
        if missing or extra:
            raise ValueError(
                f"LiDAR config keys mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
            )

        for key in _EXPECTED_KEYS:
            if type(values[key]) is not bool:
                raise TypeError(f"{key} must be a JSON boolean")

        return cls(
            uav_lidar_enabled=values["uav_lidar_enabled"],
            ugv_lidar_enabled=values["ugv_lidar_enabled"],
        )


def load_lidar_switches(path: str | Path) -> LidarSwitches:
    """Load the exact two-switch configuration from JSON."""

    with Path(path).open("r", encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, dict):
        raise TypeError("LiDAR config must be a JSON object")
    return LidarSwitches.from_mapping(values)
