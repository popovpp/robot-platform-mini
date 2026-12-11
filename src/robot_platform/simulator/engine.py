"""Симулятор одного робота: кинематика, столкновения, LiDAR и батарея."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from uuid import UUID

from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import (
    Pose,
    VelocityCommand,
    circle_hits_rectangle,
    normalize_angle,
    segment_hits_rectangle,
)
from robot_platform.domain.robot import MotionState, RobotState
from robot_platform.domain.sensors import BatteryReading, LiDARReading
from robot_platform.domain.world import World
from robot_platform.simulator.battery import Battery
from robot_platform.simulator.config import SimulatorConfig
from robot_platform.simulator.lidar import Lidar


class Simulator:
    """Детерминированный шаг dt. Маршрут симулятор не выбирает."""

    def __init__(self, world: World, config: SimulatorConfig) -> None:
        """Ставит робота в базу с нулевой скоростью."""
        base = world.waypoint(world.base_waypoint_id)
        self.world = world
        self.config = config
        self.pose = Pose(x=base.x, y=base.y, theta=config.start_theta_rad)
        self.velocity = VelocityCommand(linear=0.0, angular=0.0)
        self.command = VelocityCommand(linear=0.0, angular=0.0)
        self.connected = False
        self.motion_state = MotionState.DISCONNECTED
        self.emergency_stopped = False
        self.safety_reason: str | None = None
        self.active_task_id: UUID | None = None
        self.active_command_id: UUID | None = None
        self.lease_id: UUID | None = None
        self.simulation_time = 0.0
        self._battery = Battery(
            config.battery_initial_percent,
            idle_percent_per_s=config.battery_idle_percent_per_s,
            moving_percent_per_s=config.battery_moving_percent_per_s,
        )
        self._recorded_battery_percent = 0.0
        self._record_battery()
        self.refresh_lidar = True
        self.command_accepted_at: float | None = None
        self.paused = False
        self.commands_checked = True
        self.collision_pulse = False
        self.random = random.Random(config.seed)
        self._faults: dict[str, str] = {}
        self._lidar = Lidar(
            beams=config.lidar_beams,
            angle_increment_rad=config.lidar_angle_increment_rad,
            range_min_m=config.lidar_range_min_m,
            range_max_m=config.lidar_range_max_m,
        )
        self._measure_lidar()

    def connect(self) -> None:
        """Отмечает робота подключённым и неподвижным."""
        self.connected = True
        self.motion_state = MotionState.IDLE

    def grant(self, command_id: UUID) -> None:
        """Выдаёт право движения одной команде."""
        self.lease_id = command_id
        self.active_command_id = command_id

    def set_task(self, task_id: UUID | None) -> None:
        """Запоминает задачу, которая сейчас владеет движением."""
        self.active_task_id = task_id

    def set_lidar_failed(self, failed: bool) -> None:
        """Включает или снимает отказ LiDAR. Блокировку Safety этот вызов не снимает."""
        self.set_sensor_fault("lidar", "sensor_failure", failed)

    def set_sensor_fault(self, sensor_id: str, fault_type: str, enabled: bool) -> None:
        """Пишет отказ в список или снимает его тем же типом с enabled=false.

        После снятия сразу есть новое измерение. Latch здесь не трогается.
        """
        if fault_type != "sensor_failure" or sensor_id not in {"lidar", "battery"}:
            raise DomainError("неизвестный отказ датчика")
        if enabled:
            self._faults[sensor_id] = fault_type
        else:
            self._faults.pop(sensor_id, None)
        if sensor_id == "lidar":
            self._lidar.set_failed(enabled)
            self._measure_lidar()
            return
        self._battery.set_available(not enabled)
        self._record_battery()

    def active_faults(self) -> tuple[tuple[str, str], ...]:
        """Возвращает активные отказы как пары sensor_id и fault_type."""
        return tuple(self._faults.items())

    def pause(self) -> None:
        """Замораживает время симуляции и позу до resume."""
        self.paused = True

    def resume(self) -> None:
        """Снимает паузу и аннулирует прежнее право движения."""
        self.paused = False
        self.lease_id = None
        self.command = VelocityCommand(linear=0.0, angular=0.0)
        self.velocity = VelocityCommand(linear=0.0, angular=0.0)
        self.command_accepted_at = None
        self.commands_checked = False

    def apply_command(self, command: VelocityCommand, command_id: UUID) -> None:
        """Принимает скорость только от актуального command_id после проверенного tick."""
        if not self.commands_checked:
            return
        if self.lease_id != command_id or self.emergency_stopped:
            return
        self.command = VelocityCommand(
            linear=_clamp(command.linear, self.config.max_linear_m_s),
            angular=_clamp(command.angular, self.config.max_angular_rad_s),
        )
        self.active_command_id = command_id
        self.command_accepted_at = self.simulation_time

    def stop(self) -> bool:
        """Мгновенно обнуляет скорость. Подтверждение истинно только после этого."""
        self.command = VelocityCommand(linear=0.0, angular=0.0)
        self.velocity = VelocityCommand(linear=0.0, angular=0.0)
        if self.connected:
            self.motion_state = MotionState.STOPPED
        self.lease_id = None
        return self.velocity.linear == 0.0 and self.velocity.angular == 0.0

    def tick(self) -> None:
        """Интегрирует один шаг. Пауза и разрыв связи оставляют позу на месте."""
        if self.paused:
            return
        if not self.connected:
            self.command = VelocityCommand(linear=0.0, angular=0.0)
            self.velocity = VelocityCommand(linear=0.0, angular=0.0)
            self.motion_state = MotionState.DISCONNECTED
            return
        if self.emergency_stopped:
            self.command = VelocityCommand(linear=0.0, angular=0.0)
        linear = self.command.linear
        angular = self.command.angular
        dt = self.config.dt_s
        next_x = self.pose.x + linear * math.cos(self.pose.theta) * dt
        next_y = self.pose.y + linear * math.sin(self.pose.theta) * dt
        next_theta = normalize_angle(self.pose.theta + angular * dt)
        collided = self._body_blocked(next_x, next_y) or self._segment_blocked(
            self.pose.x, self.pose.y, next_x, next_y
        )
        self.collision_pulse = False
        if collided:
            self.command = VelocityCommand(linear=0.0, angular=0.0)
            self.velocity = VelocityCommand(linear=0.0, angular=0.0)
            self.emergency_stopped = True
            self.lease_id = None
            self.safety_reason = "collision"
            self.collision_pulse = True
        else:
            self.pose = Pose(x=next_x, y=next_y, theta=next_theta)
            self.velocity = VelocityCommand(linear=linear, angular=angular)
            if not self.emergency_stopped:
                self.safety_reason = None
        self._battery.discharge(dt, moving=abs(linear) > 0)
        self.simulation_time += dt
        self._record_battery()
        if self.refresh_lidar:
            self._measure_lidar()
        self.motion_state = _motion(self.connected, self.velocity)
        if self.emergency_stopped and self.connected:
            self.motion_state = MotionState.STOPPED
        self.commands_checked = True

    def take_collision_pulse(self) -> bool:
        """Отдаёт столкновение этого шага один раз."""
        happened = self.collision_pulse
        self.collision_pulse = False
        return happened

    def body_in_obstacle(self) -> bool:
        """Проверяет текущую позу радиусом корпуса, без запаса Safety."""
        return self._body_blocked(self.pose.x, self.pose.y)

    def clearance_hit(self, clearance_m: float) -> bool:
        """Смотрит ближайший шаг по направлению движения, а не минимум по кругу."""
        if self.command.linear == 0.0:
            return False
        dt = self.config.dt_s
        next_x = self.pose.x + self.command.linear * math.cos(self.pose.theta) * dt
        next_y = self.pose.y + self.command.linear * math.sin(self.pose.theta) * dt
        radius = self.config.robot_radius_m + clearance_m
        return self._body_blocked(next_x, next_y, radius) or self._segment_blocked(
            self.pose.x, self.pose.y, next_x, next_y, radius
        )

    def reset_simulation(self, *, keep_emergency: bool) -> None:
        """Возвращает позу, время, заряд и датчики к старту.

        Журнал задач сюда не входит. Latch остаётся у Safety, если его просят сохранить.
        """
        base = self.world.waypoint(self.world.base_waypoint_id)
        self.pose = Pose(x=base.x, y=base.y, theta=self.config.start_theta_rad)
        self.velocity = VelocityCommand(linear=0.0, angular=0.0)
        self.command = VelocityCommand(linear=0.0, angular=0.0)
        self.simulation_time = 0.0
        self._battery.set_percent(self.config.battery_initial_percent)
        self._battery.set_available(True)
        self._record_battery()
        self._faults.clear()
        self._lidar.set_failed(False)
        self._measure_lidar()
        self.paused = False
        self.lease_id = None
        self.active_command_id = None
        self.active_task_id = None
        self.command_accepted_at = None
        self.commands_checked = True
        self.collision_pulse = False
        if keep_emergency:
            self.emergency_stopped = True
            self.motion_state = (
                MotionState.STOPPED if self.connected else MotionState.DISCONNECTED
            )
            return
        self.emergency_stopped = False
        self.safety_reason = None
        self.motion_state = (
            MotionState.IDLE if self.connected else MotionState.DISCONNECTED
        )

    def snapshot(self) -> RobotState:
        """Возвращает неизменяемый снимок текущего состояния."""
        return RobotState(
            robot_id="inspection_robot_01",
            pose=self.pose,
            velocity=self.velocity,
            connected=self.connected,
            motion_state=self.motion_state,
            emergency_stopped=self.emergency_stopped,
            safety_reason=self.safety_reason,
            active_task_id=self.active_task_id,
            active_command_id=self.active_command_id,
            battery_percent=self.battery_percent,
            simulation_timestamp=self.simulation_time,
            wall_timestamp=datetime.now(UTC),
        )

    def lidar(self) -> LiDARReading:
        """Возвращает последнее измерение LiDAR."""
        return self._lidar.reading()

    @property
    def lidar_failed(self) -> bool:
        """Истина, пока отказ LiDAR числится активным."""
        return self._lidar.failed

    @property
    def battery_percent(self) -> float:
        """Возвращает последний заряд, успешно записанный из показания."""
        return self._recorded_battery_percent

    @battery_percent.setter
    def battery_percent(self, percent: float) -> None:
        """Кладёт заряд в батарею. В робота он попадает только через показание."""
        self._battery.set_percent(percent)
        self._record_battery()

    def battery(self) -> BatteryReading:
        """Возвращает показание батареи. Ноль процентов означает пустой заряд, не отказ."""
        return self._battery.reading(self.simulation_time)

    def _record_battery(self) -> None:
        """Пишет процент в робота только из успешного показания."""
        percent = self._battery.reading(self.simulation_time).percent
        if percent is not None:
            self._recorded_battery_percent = percent

    def _measure_lidar(self) -> None:
        """Просит LiDAR снять скан с текущей позы и текущего времени."""
        self._lidar.measure(self.pose, self.world, self.simulation_time)

    def _body_blocked(self, x: float, y: float, radius: float | None = None) -> bool:
        """Корпус в новой позе пересекает границу карты или препятствие."""
        if radius is None:
            radius = self.config.robot_radius_m
        if (
            x - radius < 0
            or y - radius < 0
            or x + radius > self.world.width_m
            or y + radius > self.world.height_m
        ):
            return True
        return any(
            circle_hits_rectangle(x, y, radius, obstacle.bounds)
            for obstacle in self.world.obstacles
        )

    def _segment_blocked(
        self, x0: float, y0: float, x1: float, y1: float, radius: float | None = None
    ) -> bool:
        """Отрезок шага с учётом радиуса корпуса пересекает препятствие."""
        if radius is None:
            radius = self.config.robot_radius_m
        return any(
            segment_hits_rectangle(x0, y0, x1, y1, radius, obstacle.bounds)
            for obstacle in self.world.obstacles
        )


def _clamp(value: float, limit: float) -> float:
    """Ограничивает значение симметричным пределом."""
    return max(-limit, min(limit, value))


def _motion(connected: bool, velocity: VelocityCommand) -> MotionState:
    """Выбирает DISCONNECTED, MOVING или IDLE по связи и скорости."""
    if not connected:
        return MotionState.DISCONNECTED
    if abs(velocity.linear) > 0 or abs(velocity.angular) > 0:
        return MotionState.MOVING
    return MotionState.IDLE
