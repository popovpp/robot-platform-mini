"""Модель батареи. Показание читает её, а не наоборот."""

from __future__ import annotations

from robot_platform.domain.sensors import BatteryReading, TelemetryStatus


class Battery:
    """Заряд и его разряд. Недоступный датчик не отдаёт процент наружу."""

    def __init__(
        self,
        percent: float,
        *,
        idle_percent_per_s: float,
        moving_percent_per_s: float,
    ) -> None:
        """Запоминает стартовый заряд и оба расхода из конфигурации симулятора."""
        self._percent = percent
        self._idle_percent_per_s = idle_percent_per_s
        self._moving_percent_per_s = moving_percent_per_s
        self._available = True

    def discharge(self, dt_s: float, *, moving: bool) -> None:
        """Списывает простой и, при движении, добавку за этот шаг."""
        drain = self._idle_percent_per_s
        if moving:
            drain += self._moving_percent_per_s
        self._percent = max(0.0, self._percent - drain * dt_s)

    def set_percent(self, percent: float) -> None:
        """Задаёт заряд внутри модели, не публикуя его в робота."""
        self._percent = min(100.0, max(0.0, percent))

    def set_available(self, available: bool) -> None:
        """Включает или снимает доступность датчика. Разряд при этом не останавливается."""
        self._available = available

    def reading(self, simulation_time: float) -> BatteryReading:
        """Собирает показание. При недоступности процента в нём нет."""
        if not self._available:
            return BatteryReading(
                sensor_id="battery",
                status=TelemetryStatus.UNAVAILABLE,
                percent=None,
                simulation_timestamp=simulation_time,
                error_code="sensor_failure",
            )
        return BatteryReading(
            sensor_id="battery",
            status=TelemetryStatus.OK,
            percent=self._percent,
            simulation_timestamp=simulation_time,
        )
