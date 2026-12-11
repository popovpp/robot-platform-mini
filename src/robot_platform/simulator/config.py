"""Параметры шага симуляции. Размеры мира здесь не дублируются."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

_REALTIME_N = re.compile(r"realtime_([1-9]\d*)\Z")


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

    Имя realtime означает 1. Имя realtime_N означает целое N начиная с 1.
    """
    if mode == "realtime":
        return 1
    match = _REALTIME_N.fullmatch(mode)
    if match is None:
        return None
    return int(match.group(1))


def load_simulator_config(path: Path) -> SimulatorConfig:
    """Читает simulator.yaml."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SimulatorConfig.model_validate(loaded)


def load_navigation_config(path: Path) -> NavigationConfig:
    """Читает navigation.yaml."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return NavigationConfig.model_validate(loaded)
