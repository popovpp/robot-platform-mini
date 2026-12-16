"""Параметры шага симуляции. Размеры мира здесь не дублируются."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

_REALTIME_MAX = 10
_REALTIME_N = re.compile(r"realtime_([1-9]\d*)\Z")
_CLOCK_MODES = frozenset({"fast", "manual", "realtime"})


class SimulatorConfig(BaseModel):
    """Числовые пределы кинематики, батареи и LiDAR."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dt_s: float = Field(gt=0)
    mode: str
    seed: int
    robot_radius_m: float = Field(gt=0)
    max_linear_m_s: float = Field(gt=0)
    max_angular_rad_s: float = Field(gt=0)
    start_theta_rad: float
    battery_initial_percent: float = Field(ge=0, le=100)
    battery_idle_percent_per_s: float = Field(ge=0)
    battery_moving_percent_per_s: float = Field(ge=0)
    lidar_beams: int = Field(gt=0)
    lidar_angle_increment_rad: float = Field(gt=0)
    lidar_range_min_m: float = Field(gt=0)
    lidar_range_max_m: float = Field(gt=0)

    @field_validator("mode")
    @classmethod
    def clock_mode(cls, value: str) -> str:
        """Принимает fast, manual, realtime и realtime_N при N от 1 до 10."""
        if value in _CLOCK_MODES or realtime_factor(value) is not None:
            return value
        raise ValueError(
            "режим часов: fast, manual, realtime или realtime_N, N от 1 до 10"
        )


class NavigationConfig(BaseModel):
    """Параметры сетки и контроллера пути."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resolution_m: float = Field(gt=0)
    safety_margin_m: float = Field(ge=0)
    position_tolerance_m: float = Field(gt=0)
    angular_kp: float = Field(gt=0)
    goal_slowdown_m: float = Field(gt=0)
    timeout_simulation_s: float = Field(gt=0)


def realtime_factor(mode: str) -> int | None:
    """Возвращает множитель часов realtime. Для прочих режимов возвращает None.

    Имя realtime означает 1. Имя realtime_N означает целое N от 1 до 10.
    """
    if mode == "realtime":
        return 1
    match = _REALTIME_N.fullmatch(mode)
    if match is None:
        return None
    factor = int(match.group(1))
    if factor > _REALTIME_MAX:
        return None
    return factor


def load_simulator_config(path: Path) -> SimulatorConfig:
    """Читает simulator.yaml."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SimulatorConfig.model_validate(loaded)


def load_navigation_config(path: Path) -> NavigationConfig:
    """Читает navigation.yaml."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return NavigationConfig.model_validate(loaded)
