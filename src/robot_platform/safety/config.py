"""Параметры Safety. Геометрия мира здесь не дублируется."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class SafetyConfig(BaseModel):
    """Свежесть LiDAR, запас корпуса, watchdog и порог предупреждения о заряде."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lidar_max_age_simulation_s: float = Field(gt=0)
    safety_margin_m: float = Field(ge=0)
    minimum_clearance_m: float = Field(ge=0)
    velocity_watchdog_s: float = Field(gt=0)
    battery_low_percent: float = Field(ge=0, le=100)


def load_safety_config(path: Path) -> SafetyConfig:
    """Читает safety.yaml."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SafetyConfig.model_validate(loaded)
