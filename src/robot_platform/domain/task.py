"""Задача пользователя и переходы её статусов."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Pose
from robot_platform.domain.sensors import TelemetryStatus


class TaskStatus(StrEnum):
    """Статус пользовательской задачи. PAUSED в срезе нет."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


# Статусы, после которых задача больше не едет.
TERMINAL = frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED})


class StepStatus(StrEnum):
    """Статус одного шага плана."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    CANCELLED = "CANCELLED"


class TaskSource(StrEnum):
    """Канал, из которого пришла задача."""

    TEXT = "text"
    VOICE = "voice"
    API = "api"
    SYSTEM = "system"


_TRANSITIONS: dict[TaskStatus, set[TaskStatus]] = {
    TaskStatus.PENDING: {TaskStatus.RUNNING, TaskStatus.FAILED, TaskStatus.CANCELLED},
    TaskStatus.RUNNING: {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED},
}


class VisitRecord(BaseModel):
    """Факт посещения точки и статус датчика в этот момент."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    waypoint_id: str
    pose: Pose
    lidar_status: TelemetryStatus


class TaskResult(BaseModel):
    """Фактический отчёт задачи. Числа берутся из платформы."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    visits: list[VisitRecord] = Field(default_factory=list)


class StepRecord(BaseModel):
    """Один шаг плана и его статус."""

    model_config = ConfigDict(extra="forbid")

    skill: str
    status: StepStatus = StepStatus.PENDING


class Task(BaseModel):
    """Пользовательская задача. Терминальный статус больше не меняется."""

    model_config = ConfigDict(extra="forbid")

    task_id: UUID = Field(default_factory=uuid4)
    request_id: UUID = Field(default_factory=uuid4)
    source: TaskSource = TaskSource.SYSTEM
    description: str
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    current_step: int | None = None
    steps: list[StepRecord]
    result: TaskResult = Field(default_factory=TaskResult)
    error: str | None = None
    notice: str | None = None

    def mark(
        self, status: TaskStatus, *, now: datetime, error: str | None = None
    ) -> None:
        """Переводит задачу в допустимый следующий статус."""
        allowed = _TRANSITIONS.get(self.status, set())
        if status not in allowed:
            raise DomainError(f"нельзя перейти из {self.status} в {status}")
        self.status = status
        if status is TaskStatus.RUNNING:
            self.started_at = now
        if status in TERMINAL:
            self.finished_at = now
        if error is not None:
            self.error = error
