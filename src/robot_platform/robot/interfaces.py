"""Порты робота и ручных шагов симуляции."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from robot_platform.domain.geometry import VelocityCommand
from robot_platform.domain.robot import RobotState, StopResult
from robot_platform.domain.sensors import SensorReading


class RobotPort(Protocol):
    """Низкоуровневое управление. Высокоуровневого navigate_to здесь нет."""

    async def connect(self) -> None:
        """Подключает робота."""

    async def disconnect(self) -> None:
        """Отключает робота."""

    async def get_state(self) -> RobotState:
        """Возвращает текущий снимок."""

    async def set_velocity(self, command: VelocityCommand, command_id: UUID) -> None:
        """Задаёт скорость от имени одной команды."""

    async def stop(self) -> StopResult:
        """Останавливает робота и сообщает, подтверждена ли остановка."""

    async def get_sensor_data(self, sensor_id: str) -> SensorReading:
        """Возвращает показание датчика по стабильному ключу."""


class MotionLease(Protocol):
    """Право выдавать ненулевую скорость одной команде."""

    def grant(self, command_id: UUID) -> None:
        """Назначает владельца движения."""


class MotionClock(Protocol):
    """Один шаг времени и выдержка режима. Навигация не знает конкретный симулятор."""

    def step(self) -> None:
        """Продвигает simulation time на dt."""

    async def pace(self) -> None:
        """Выдерживает режим часов после шага. manual ничего не ждёт."""
