"""Проверки шага симуляции, столкновения, LiDAR и права движения."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from robot_platform.domain.geometry import Pose, VelocityCommand
from robot_platform.domain.sensors import TelemetryStatus
from robot_platform.simulator.config import load_simulator_config
from robot_platform.simulator.engine import Simulator
from robot_platform.simulator.loader import load_world

ROOT = Path(__file__).resolve().parents[2]


def _simulator() -> Simulator:
    config = load_simulator_config(ROOT / "configs" / "simulator.yaml")
    world = load_world(
        ROOT / "configs" / "worlds" / "construction_site.json",
        robot_radius_m=config.robot_radius_m,
    )
    simulator = Simulator(world, config)
    simulator.connect()
    return simulator


def test_linear_speed_is_clamped() -> None:
    """Команда 1 м/с за одну секунду сдвигает робота на 0.8 м, а не на 1 м."""
    simulator = _simulator()
    command_id = uuid4()
    simulator.grant(command_id)
    simulator.apply_command(VelocityCommand(linear=1.0, angular=0.0), command_id)
    for _ in range(20):
        simulator.tick()
    base = simulator.world.waypoint(simulator.world.base_waypoint_id)
    assert simulator.pose.x == pytest.approx(base.x + 0.8)
    assert simulator.pose.y == pytest.approx(base.y)


def test_foreign_command_id_does_not_change_speed() -> None:
    """Чужой command_id не затирает уже принятую скорость."""
    simulator = _simulator()
    command_id = uuid4()
    simulator.grant(command_id)
    simulator.apply_command(VelocityCommand(linear=0.8, angular=0.0), command_id)
    simulator.apply_command(VelocityCommand(linear=0.0, angular=0.0), uuid4())
    simulator.tick()
    assert simulator.velocity.linear == pytest.approx(0.8)


def test_body_does_not_enter_central_block() -> None:
    """Корпус останавливается у границы препятствия."""
    simulator = _simulator()
    simulator.pose = Pose(x=9.6, y=10.0, theta=0.0)
    command_id = uuid4()
    simulator.grant(command_id)
    simulator.apply_command(VelocityCommand(linear=0.8, angular=0.0), command_id)
    for _ in range(30):
        simulator.tick()
    assert simulator.pose.x + simulator.config.robot_radius_m <= 10.0 + 1e-9
    assert simulator.velocity.linear == 0.0
    assert simulator.emergency_stopped
    assert simulator.safety_reason == "collision"


def test_lidar_failure_clears_ranges() -> None:
    """Отказ LiDAR отдаёт ranges = null, а не нулевые дальности."""
    simulator = _simulator()
    reading = simulator.lidar()
    assert reading.ranges is not None
    assert len(reading.ranges) == 72
    assert all(math_range <= 8.0 for math_range in reading.ranges)
    simulator.set_lidar_failed(True)
    failed = simulator.lidar()
    assert failed.status is TelemetryStatus.FAILED
    assert failed.ranges is None


def test_battery_drains_faster_while_moving() -> None:
    """За секунду движения заряд падает на базовый плюс дополнительный расход."""
    simulator = _simulator()
    command_id = uuid4()
    simulator.grant(command_id)
    simulator.apply_command(VelocityCommand(linear=0.8, angular=0.0), command_id)
    for _ in range(20):
        simulator.tick()
    assert simulator.battery_percent == pytest.approx(100 - 0.07)
    reading = simulator.battery()
    assert reading.status is TelemetryStatus.OK
    assert reading.percent == pytest.approx(simulator.battery_percent)


def test_unavailable_battery_does_not_overwrite_the_robot() -> None:
    """Недоступное показание не затирает уже записанный заряд нулём или новым числом."""
    simulator = _simulator()
    simulator.battery_percent = 40
    simulator.set_sensor_fault("battery", "sensor_failure", True)
    hidden = simulator.battery()
    assert hidden.status is TelemetryStatus.UNAVAILABLE
    assert hidden.percent is None
    command_id = uuid4()
    simulator.grant(command_id)
    simulator.apply_command(VelocityCommand(linear=0.8, angular=0.0), command_id)
    for _ in range(20):
        simulator.tick()
    assert simulator.battery_percent == pytest.approx(40)
    simulator.set_sensor_fault("battery", "sensor_failure", False)
    restored = simulator.battery()
    assert restored.status is TelemetryStatus.OK
    assert restored.percent == pytest.approx(40 - 0.07)
    assert simulator.battery_percent == pytest.approx(restored.percent)


def test_lidar_reading_keeps_the_last_measurement() -> None:
    """Повторное чтение отдаёт снятый скан и не подменяет время измерения."""
    simulator = _simulator()
    measured = simulator.lidar()
    assert measured.ranges is not None
    assert len(measured.ranges) == 72
    simulator.simulation_time = 5
    again = simulator.lidar()
    assert again.simulation_timestamp == measured.simulation_timestamp
    assert again.ranges == measured.ranges
