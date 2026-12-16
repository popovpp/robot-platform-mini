"""Цель и результат одной навигационной команды."""

from __future__ import annotations

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Pose, StableKey


class NavigationStatus(StrEnum):
    """Жизненный цикл одной команды движения."""

    PENDING = "PENDING"
    PLANNING = "PLANNING"
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


# Статусы, после которых проезд больше не продолжается.
TERMINAL = frozenset(
    {
        NavigationStatus.COMPLETED,
        NavigationStatus.FAILED,
        NavigationStatus.CANCELLED,
    }
)


class NavigationGoal(BaseModel):
    """Ровно одна цель: ключ точки или поза. Курс в точке не требуется."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_waypoint_id: StableKey | None = None
    target_pose: Pose | None = None
    position_tolerance_m: float = Field(gt=0)
    timeout_simulation_s: float = Field(gt=0)

    @model_validator(mode="after")
    def exactly_one_target(self) -> NavigationGoal:
        """Запрещает пустую цель и две цели сразу."""
        has_waypoint = self.target_waypoint_id is not None
        has_pose = self.target_pose is not None
        if has_waypoint == has_pose:
            raise DomainError("у цели навигации должна быть ровно одна точка")
        return self


class NavigationState(BaseModel):
    """Текущий статус одной команды, пока она ещё не закрыта результатом."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    command_id: UUID
    status: NavigationStatus
    route_index: int | None = None
    error_code: str | None = None


class NavigationResult(BaseModel):
    """Итог навигации фиксируется один раз."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    command_id: UUID
    status: NavigationStatus
    final_pose: Pose
    distance_travelled_m: float = Field(ge=0)
    duration_simulation_s: float = Field(ge=0)
    error_code: str | None = None
    error_message: str | None = None
