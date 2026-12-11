"""Обёртка симулятора под порт Safety. Guard этот модуль не импортирует."""

from __future__ import annotations

from robot_platform.domain.geometry import VelocityCommand
from robot_platform.domain.robot import MotionState
from robot_platform.domain.sensors import LiDARReading
from robot_platform.simulator.engine import Simulator


class SimulatorView:
    """Читает и гасит симулятор так, как это нужно SafetyGuard."""

    def __init__(self, simulator: Simulator) -> None:
        """Сохраняет симулятор, которым владеет адаптер."""
        self._simulator = simulator

    def simulation_time(self) -> float:
        """Возвращает время симуляции."""
        return self._simulator.simulation_time

    def is_connected(self) -> bool:
        """Возвращает флаг связи."""
        return self._simulator.connected

    def is_emergency(self) -> bool:
        """Возвращает флаг аварийной остановки."""
        return self._simulator.emergency_stopped

    def safety_reason(self) -> str | None:
        """Возвращает причину блокировки с площадки."""
        return self._simulator.safety_reason

    def command_accepted_at(self) -> float | None:
        """Возвращает момент принятия команды скорости."""
        return self._simulator.command_accepted_at

    def lidar_reading(self) -> LiDARReading:
        """Возвращает последнее измерение LiDAR."""
        return self._simulator.lidar()

    def linear_speed(self) -> float:
        """Возвращает линейную скорость."""
        return self._simulator.velocity.linear

    def angular_speed(self) -> float:
        """Возвращает угловую скорость."""
        return self._simulator.velocity.angular

    def battery_percent(self) -> float:
        """Возвращает заряд."""
        return self._simulator.battery_percent

    def lidar_failed(self) -> bool:
        """Возвращает флаг отказа LiDAR."""
        return self._simulator.lidar_failed

    def zero_command(self) -> None:
        """Обнуляет только команду. Фактическая скорость гасится следующим tick."""
        self._simulator.command = VelocityCommand(linear=0.0, angular=0.0)

    def engage_stop(self, reason: str) -> None:
        """Обнуляет команду, скорость и право движения до записи в шину."""
        simulator = self._simulator
        simulator.emergency_stopped = True
        simulator.lease_id = None
        simulator.command = VelocityCommand(linear=0.0, angular=0.0)
        simulator.velocity = VelocityCommand(linear=0.0, angular=0.0)
        simulator.safety_reason = reason
        if simulator.connected:
            simulator.motion_state = MotionState.STOPPED

    def release_emergency(self) -> None:
        """Снимает аварийный флаг и причину."""
        self._simulator.emergency_stopped = False
        self._simulator.safety_reason = None
        self._simulator.lease_id = None

    def set_idle(self) -> None:
        """Ставит IDLE, не создавая задачу."""
        self._simulator.motion_state = MotionState.IDLE

    def clearance_hit(self, clearance_m: float) -> bool:
        """Просит симулятор проверить ближайший шаг с запасом корпуса."""
        return self._simulator.clearance_hit(clearance_m)

    def body_in_obstacle(self) -> bool:
        """Проверяет, сидит ли корпус в препятствии."""
        return self._simulator.body_in_obstacle()

    def take_collision_pulse(self) -> bool:
        """Забирает импульс столкновения у симулятора."""
        return self._simulator.take_collision_pulse()
