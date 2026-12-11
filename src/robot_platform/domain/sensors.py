"""Показания датчиков. Недоступность не кодируется нулём."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from robot_platform.domain.geometry import StableKey


class TelemetryStatus(StrEnum):
    """Качество измерения."""

    OK = "OK"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"
    UNAVAILABLE = "UNAVAILABLE"
    STALE = "STALE"


class LiDARReading(BaseModel):
    """Круговой обзор. При отказе ranges равен null."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sensor_id: StableKey
    status: TelemetryStatus
    angle_min: float
    angle_increment: float
    ranges: list[float] | None
    range_min: float
    range_max: float
    simulation_timestamp: float
    error_code: str | None = None

    def beam_count(self) -> int:
        """Возвращает число лучей или ноль при отказе."""
        if self.ranges is None:
            return 0
        return len(self.ranges)


class BatteryReading(BaseModel):
    """Заряд в процентах. Недоступное значение отсутствует, а не равно нулю."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sensor_id: StableKey
    status: TelemetryStatus
    percent: float | None = Field(default=None, ge=0, le=100)
    simulation_timestamp: float
    error_code: str | None = None


SensorReading = LiDARReading | BatteryReading
