"""Тела запросов и ответов. Из них FastAPI собирает OpenAPI."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from robot_platform.domain.sensors import BatteryReading, LiDARReading
from robot_platform.domain.world import Area, Obstacle, RestrictedZone, Waypoint


class ErrorInfo(BaseModel):
    """Одна ошибка запроса."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    request_id: str
    details: dict[str, Any]


class ErrorBody(BaseModel):
    """Тело, которым API отвечает на любой отказ."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorInfo


class HealthBody(BaseModel):
    """Liveness или readiness."""

    model_config = ConfigDict(extra="forbid")

    status: str


class PoseBody(BaseModel):
    """Поза в ответе API."""

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    theta: float


class VelocityBody(BaseModel):
    """Скорость в ответе API."""

    model_config = ConfigDict(extra="forbid")

    linear: float
    angular: float


class RobotStateBody(BaseModel):
    """Снимок робота плюс latch и статус LiDAR для подписи карты."""

    model_config = ConfigDict(extra="forbid")

    robot_id: str
    pose: PoseBody
    velocity: VelocityBody
    connected: bool
    motion_state: str
    emergency_stopped: bool
    safety_reason: str | None
    active_task_id: UUID | None
    active_command_id: UUID | None
    battery_percent: float
    simulation_timestamp: float
    wall_timestamp: datetime
    latched: bool
    lidar_status: str


class SensorsBody(BaseModel):
    """Показания LiDAR и батареи. Отказ не кодируется нулём."""

    model_config = ConfigDict(extra="forbid")

    lidar: LiDARReading
    battery: BatteryReading


class VisitBody(BaseModel):
    """Посещение точки в отчёте задачи."""

    model_config = ConfigDict(extra="forbid")

    waypoint_id: str
    pose: PoseBody
    lidar_status: str


class TaskReportBody(BaseModel):
    """Шаблонный отчёт. Его собирает API из посещений и ошибки, без LLM."""

    model_config = ConfigDict(extra="forbid")

    status: str
    partial: bool
    error: str | None
    visits: list[VisitBody]


class StepBody(BaseModel):
    """Статус одного шага плана."""

    model_config = ConfigDict(extra="forbid")

    skill: str
    status: str


class TaskResultBody(BaseModel):
    """Посещения, сохранённые исполнителем."""

    model_config = ConfigDict(extra="forbid")

    visits: list[VisitBody]


class TaskBody(BaseModel):
    """Задача и её отчёт."""

    model_config = ConfigDict(extra="forbid")

    task_id: UUID
    request_id: UUID
    source: str
    description: str
    status: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    current_step: int | None
    steps: list[StepBody]
    result: TaskResultBody
    error: str | None
    notice: str | None = None
    report: TaskReportBody


class CommandBody(BaseModel):
    """Ответ на команду агента. Для ACTION task_id и фраза принятия заполнены."""

    model_config = ConfigDict(extra="forbid")

    task_id: UUID | None
    intent: str
    clarification_question: str | None
    response: str | None


class NavigationRequest(BaseModel):
    """Цель навигации. Ровно одно поле проверяет маршрут, не схема."""

    model_config = ConfigDict(extra="forbid")

    target_waypoint_id: str | None = None
    target_pose: PoseBody | None = None


class NavigationAccepted(BaseModel):
    """Принятая навигация. Приезд этим ответом не подтверждается."""

    model_config = ConfigDict(extra="forbid")

    task_id: UUID
    command_id: UUID


class AgentCommand(BaseModel):
    """Текст команды и необязательный готовый план профиля core."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    plan: dict[str, Any] | None = None


class FaultRequest(BaseModel):
    """Включение или снятие отказа датчика."""

    model_config = ConfigDict(extra="forbid")

    sensor_id: str
    fault_type: str
    enabled: bool


class FaultBody(BaseModel):
    """Подтверждение принятого отказа."""

    model_config = ConfigDict(extra="forbid")

    sensor_id: str
    fault_type: str
    enabled: bool


class SimulationStateBody(BaseModel):
    """Режим часов, номер tick, время и пауза."""

    model_config = ConfigDict(extra="forbid")

    mode: str
    tick: int
    simulation_time: float
    paused: bool
    pacing: bool


class WorldBody(BaseModel):
    """Геометрия загруженного мира и радиус робота."""

    model_config = ConfigDict(extra="forbid")

    world_id: str
    name: str
    width_m: float
    height_m: float
    base_waypoint_id: str
    obstacles: list[Obstacle]
    restricted_zones: list[RestrictedZone]
    waypoints: list[Waypoint]
    areas: list[Area]
    robot_radius_m: float


class MetricsBody(BaseModel):
    """Снимок метрик. Голосовые поля пустые, пока гарнитура не работает."""

    model_config = ConfigDict(extra="forbid")

    active_task_id: UUID | None
    latched: bool
    simulation_time: float
    last_tick_duration_s: float
    event_loop_lag_s: float
    event_queue_length: int
    inference_queue_length: int | None
    inference_queue_wait_s: float | None
    inference_s: float | None
    asr_s: float | None = None
    tts_first_s: float | None = None
    tts_s: float | None = None
    barge_in_s: float | None = None
    rss_bytes: int
    cpu_time_s: float


class SafetyResetBody(BaseModel):
    """Состояние после успешного снятия latch."""

    model_config = ConfigDict(extra="forbid")

    latched: bool
    motion_state: str


class StopBody(BaseModel):
    """Подтверждение независимой остановки."""

    model_config = ConfigDict(extra="forbid")

    stop_requested: bool
    stop_confirmed: bool
    emergency_latched: bool
    simulation_timestamp: float
    error_code: str | None = None


API_ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorBody},
    401: {"model": ErrorBody},
    404: {"model": ErrorBody},
    409: {"model": ErrorBody},
    422: {"model": ErrorBody},
    500: {"model": ErrorBody},
    503: {"model": ErrorBody},
}
