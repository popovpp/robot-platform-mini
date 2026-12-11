"""Состояние робота и результат остановки."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from robot_platform.domain.geometry import Pose, StableKey, VelocityCommand


class MotionState(StrEnum):
    """Фактическое движение, а не этап инспекции."""

    IDLE = "IDLE"
    MOVING = "MOVING"
    STOPPED = "STOPPED"
    DISCONNECTED = "DISCONNECTED"


class RobotState(BaseModel):
    """Согласованный снимок робота на один момент времени."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    robot_id: StableKey
    pose: Pose
    velocity: VelocityCommand
    connected: bool
    motion_state: MotionState
    emergency_stopped: bool
    safety_reason: str | None
    active_task_id: UUID | None
    active_command_id: UUID | None
    battery_percent: float = Field(ge=0, le=100)
    simulation_timestamp: float = Field(ge=0)
    wall_timestamp: datetime


class StopResult(BaseModel):
    """Подтверждение остановки по данным адаптера."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stop_requested: bool
    stop_confirmed: bool
    emergency_latched: bool
    simulation_timestamp: float
    error_code: str | None = None
