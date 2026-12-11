"""Порт площадки для Safety. Класс симулятора сюда не входит."""

from __future__ import annotations

from typing import Protocol

from robot_platform.domain.sensors import LiDARReading


class SafetyPort(Protocol):
    """Снимок, гашение команды и прогноз одного шага. Реализацию выбирает сборка."""

    def simulation_time(self) -> float:
        """Возвращает текущее время симуляции в секундах."""

    def is_connected(self) -> bool:
        """Истина, пока канал к роботу открыт."""

    def is_emergency(self) -> bool:
        """Истина, пока площадка держит аварийную остановку."""

    def safety_reason(self) -> str | None:
        """Причина последней блокировки или пусто."""

    def command_accepted_at(self) -> float | None:
        """Время симуляции, когда текущая команда скорости была принята."""

    def lidar_reading(self) -> LiDARReading:
        """Возвращает последнее измерение LiDAR."""

    def linear_speed(self) -> float:
        """Текущая линейная скорость, м/с."""

    def angular_speed(self) -> float:
        """Текущая угловая скорость, рад/с."""

    def battery_percent(self) -> float:
        """Текущий заряд в процентах."""

    def lidar_failed(self) -> bool:
        """Истина, пока отказ LiDAR числится активным."""

    def zero_command(self) -> None:
        """Обнуляет команду скорости, не ставя latch."""

    def engage_stop(self, reason: str) -> None:
        """Ставит аварийный стоп и нулевую скорость до публикации события."""

    def release_emergency(self) -> None:
        """Снимает аварийный флаг площадки после успешного reset."""

    def set_idle(self) -> None:
        """Переводит подключённого робота в IDLE."""

    def clearance_hit(self, clearance_m: float) -> bool:
        """Истина, если ближайший шаг по курсу задевает корпус с запасом."""

    def body_in_obstacle(self) -> bool:
        """Истина, если корпус уже пересекает препятствие."""

    def take_collision_pulse(self) -> bool:
        """Забирает признак столкновения этого шага и сбрасывает его."""
