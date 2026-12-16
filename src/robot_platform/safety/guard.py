"""Latch, свежесть LiDAR, watchdog и прогноз ближайшего шага."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

from robot_platform.domain.errors import DomainError
from robot_platform.domain.events import EventSink, PlatformEvent
from robot_platform.domain.sensors import LiDARReading, TelemetryStatus
from robot_platform.safety.config import SafetyConfig
from robot_platform.safety.port import SafetyPort

_BLOCKING_LIDAR = {
    TelemetryStatus.FAILED,
    TelemetryStatus.UNAVAILABLE,
    TelemetryStatus.STALE,
}


class SafetyError(DomainError):
    """Reset отклонён: связь, датчик, скорость или корпус ещё не позволяют снять latch."""


class SafetyGuard:
    """Запрещает ненулевое движение при latch, плохом LiDAR и протухшей команде."""

    def __init__(
        self,
        config: SafetyConfig,
        port: SafetyPort,
        sink: EventSink | None = None,
    ) -> None:
        """Запоминает пороги и порт робота. Класс симулятора guard не хранит."""
        self._config = config
        self._port = port
        self._sink = sink
        self._latched = False
        self._reason: str | None = None
        self._battery_warned = False
        self._lidar_listener: Callable[[], None] | None = None

    @property
    def latched(self) -> bool:
        """Истина, пока явный reset не снял блокировку."""
        return self._latched

    @property
    def reason(self) -> str | None:
        """Причина текущего latch. Пусто, если блокировки нет."""
        return self._reason

    def battery_low(self, percent: float) -> bool:
        """Низкий заряд — предупреждение. Движение из-за него не запрещается."""
        return percent <= self._config.battery_low_percent

    def lidar_blocks(self, reading: LiDARReading, now: float) -> bool:
        """Отказ, недоступность, STALE и возраст старше порога запрещают ход."""
        if reading.status in _BLOCKING_LIDAR:
            return True
        age = now - reading.simulation_timestamp
        return age > self._config.lidar_max_age_simulation_s

    def set_lidar_listener(self, listener: Callable[[], None]) -> None:
        """Назначает уведомление о первой фиксации отказа LiDAR."""
        self._lidar_listener = listener

    def engage(self, reason: str) -> None:
        """Ставит latch и гасит скорость. Событие пишется только после этого."""
        repeat = self._latched and self._reason == reason
        self._latched = True
        self._reason = reason
        self._port.engage_stop(reason)
        if reason == "collision":
            self._publish("collision", reason=reason)
        elif reason == "lidar":
            self._publish("lidar", reason=reason)
            if not repeat and self._lidar_listener is not None:
                self._lidar_listener()
        self._publish("latch", reason=reason)

    def observe(self) -> None:
        """Подхватывает столкновение, которое площадка уже зафиксировала."""
        if self._port.is_emergency() and not self._latched:
            self._latched = True
            self._reason = self._port.safety_reason() or "emergency"
        if self._port.take_collision_pulse():
            self._publish("collision", reason="collision")
            self._publish("latch", reason="collision")

    def before_tick(self) -> None:
        """Проверяет свежесть и ближайший шаг до интегрирования позы."""
        self.observe()
        if self._latched or self._port.is_emergency():
            self._port.zero_command()
            return
        if self.lidar_blocks(self._port.lidar_reading(), self._port.simulation_time()):
            self.engage("lidar")
            return
        if self._command_expired():
            self._port.zero_command()
            return
        if self._port.clearance_hit(self._config.minimum_clearance_m):
            self.engage("collision")

    def after_tick(self) -> None:
        """Фиксирует столкновение шага и один раз предупреждает о низком заряде."""
        self.observe()
        percent = self._port.battery_percent()
        if self.battery_low(percent) and not self._battery_warned:
            self._battery_warned = True
            self._publish("BatteryLow", percent=f"{percent:.2f}")

    def note_sensor_recovered(self, sensor_id: str) -> None:
        """Пишет SensorRecovered. Latch этот вызов не снимает."""
        self._publish("SensorRecovered", sensor_id=sensor_id)

    def reset(self) -> None:
        """Снимает latch, если связь, датчик, скорость и корпус это позволяют.

        Новую задачу этот метод не создаёт.
        """
        if not self._port.is_connected():
            raise SafetyError("нет соединения")
        reading = self._port.lidar_reading()
        if self._port.lidar_failed() or self.lidar_blocks(
            reading, self._port.simulation_time()
        ):
            raise SafetyError("LiDAR не исправен")
        if (
            abs(self._port.linear_speed()) > 1e-9
            or abs(self._port.angular_speed()) > 1e-9
        ):
            raise SafetyError("скорость не нулевая")
        if self._port.body_in_obstacle():
            raise SafetyError("корпус в препятствии")
        self._latched = False
        self._reason = None
        self._port.release_emergency()
        self._port.set_idle()
        self._publish("reset")

    def _command_expired(self) -> bool:
        """С момента принятой команды прошло не меньше окна watchdog."""
        accepted = self._port.command_accepted_at()
        if accepted is None:
            return False
        age = self._port.simulation_time() - accepted
        return age >= self._config.velocity_watchdog_s

    def _publish(self, name: str, **attributes: str) -> None:
        """Отдаёт событие в шину после того, как состояние уже изменено."""
        if self._sink is None:
            return
        self._sink.publish(
            PlatformEvent(
                event_id=uuid4(),
                name=name,
                wall_timestamp=datetime.now(UTC),
                simulation_timestamp=self._port.simulation_time(),
                attributes=attributes,
            )
        )
