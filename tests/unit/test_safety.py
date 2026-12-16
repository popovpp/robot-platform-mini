"""Проверки Safety: датчик, watchdog, запоздалая скорость, reset и конфликт задач."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from robot_platform.composition import build_manual_stack
from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Pose, VelocityCommand
from robot_platform.domain.navigation import NavigationGoal, NavigationStatus
from robot_platform.domain.robot import MotionState, RobotState, StopResult
from robot_platform.domain.sensors import LiDARReading, TelemetryStatus
from robot_platform.domain.task import StepRecord, Task, TaskStatus
from robot_platform.navigation.hooks import RunObserver
from robot_platform.navigation.service import NavigationService
from robot_platform.safety.config import load_safety_config
from robot_platform.safety.guard import SafetyError
from robot_platform.simulator.config import (
    load_navigation_config,
    load_simulator_config,
)

ROOT = Path(__file__).resolve().parents[2]

_PLAN = {
    "intent": "ACTION",
    "actions": [{"skill": "return_to_base", "parameters": {}}],
    "clarification_question": None,
}


def _reading(status: TelemetryStatus, timestamp: float) -> LiDARReading:
    """Собирает показание LiDAR для чистой проверки политики."""
    ranges = None if status is TelemetryStatus.FAILED else [1.0]
    return LiDARReading(
        sensor_id="lidar",
        status=status,
        angle_min=0.0,
        angle_increment=0.1,
        ranges=ranges,
        range_min=0.1,
        range_max=8.0,
        simulation_timestamp=timestamp,
    )


def test_safety_config_matches_the_slice() -> None:
    """Пороги safety.yaml совпадают с рабочим ТЗ."""
    config = load_safety_config(ROOT / "configs" / "safety.yaml")
    assert config.lidar_max_age_simulation_s == pytest.approx(0.15)
    assert config.safety_margin_m == pytest.approx(0.10)
    assert config.minimum_clearance_m == pytest.approx(0.10)
    assert config.velocity_watchdog_s == pytest.approx(0.20)
    assert config.battery_low_percent == pytest.approx(20)


def test_lidar_policy_and_battery_warning() -> None:
    """Отказ и STALE блокируют ход, низкий заряд только предупреждает."""
    stack = build_manual_stack(ROOT, mode="manual")
    safety = stack.safety
    assert safety.lidar_blocks(_reading(TelemetryStatus.FAILED, 0.0), 0.0)
    assert safety.lidar_blocks(_reading(TelemetryStatus.STALE, 0.0), 0.0)
    assert safety.lidar_blocks(_reading(TelemetryStatus.OK, 0.0), 0.16)
    assert not safety.lidar_blocks(_reading(TelemetryStatus.OK, 0.0), 0.15)
    assert not safety.lidar_blocks(_reading(TelemetryStatus.DEGRADED, 0.0), 0.0)
    assert safety.battery_low(20)
    assert not safety.battery_low(20.1)


def test_watchdog_zeroes_speed_without_latch() -> None:
    """Без обновления команды 0,20 с следующий tick идёт с нулевой скоростью."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        command_id = uuid4()
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        for _ in range(4):
            stack.adapter.step()
        moving = await stack.adapter.get_state()
        assert moving.velocity.linear == pytest.approx(0.8)
        stack.adapter.step()
        stopped = await stack.adapter.get_state()
        assert stopped.velocity.linear == 0.0
        assert not stack.safety.latched

    asyncio.run(run())


def test_stale_lidar_blocks_new_motion() -> None:
    """Просроченный LiDAR не даёт принять ненулевую скорость."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        stack.simulator.refresh_lidar = False
        await stack.adapter.connect()
        command_id = uuid4()
        stack.adapter.grant(command_id)
        command = VelocityCommand(linear=0.8, angular=0.0)
        for _ in range(4):
            await stack.adapter.set_velocity(command, command_id)
            stack.adapter.step()
        await stack.adapter.set_velocity(command, command_id)
        stack.adapter.step()
        state = await stack.adapter.get_state()
        assert stack.safety.latched
        assert state.velocity.linear == 0.0

    asyncio.run(run())


def test_late_velocity_after_stop_stays_zero() -> None:
    """После STOP запоздалая команда скорость не поднимает."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        stopped = await stack.application.emergency_stop()
        assert stopped.stop_confirmed
        assert stopped.emergency_latched
        command_id = uuid4()
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        stack.adapter.step()
        state = await stack.adapter.get_state()
        assert state.velocity.linear == 0.0
        assert state.velocity.angular == 0.0
        assert stack.safety.latched

    asyncio.run(run())


def test_reset_refuses_failed_lidar_and_creates_no_task() -> None:
    """Неисправный LiDAR не даёт снять latch, успешный reset задачу не создаёт."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        stack.simulator.set_lidar_failed(True)
        stack.safety.engage("lidar")
        with pytest.raises(SafetyError):
            stack.application.reset()
        assert stack.safety.latched
        assert stack.application.tasks == []
        stack.simulator.set_lidar_failed(False)
        stack.application.reset()
        state = await stack.adapter.get_state()
        assert not stack.safety.latched
        assert state.motion_state is MotionState.IDLE
        assert stack.application.tasks == []

    asyncio.run(run())


def test_lidar_failure_is_logged_and_announced_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Первая фиксация отказа пишет фразу и отдаёт её голосу. Повтор молчит."""
    stack = build_manual_stack(ROOT, mode="manual")
    spoken: list[str] = []
    stack.application._announce = spoken.append
    with caplog.at_level("INFO", logger="robot_platform.application"):
        stack.safety.engage("lidar")
        stack.safety.engage("lidar")
    messages = [record.getMessage() for record in caplog.records]
    assert messages.count("Lidar failed.") == 1
    notice = next(
        record for record in caplog.records if record.getMessage() == "Lidar failed."
    )
    assert getattr(notice, "fields", {})["response"] == "Lidar failed."
    assert spoken == ["Lidar failed."]


def test_navigation_reserves_the_robot_before_the_route() -> None:
    """Пока маршрут строится, второй запрос не открывает вторую поездку."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        started = asyncio.Event()
        release = asyncio.Event()
        original = stack.navigation.start_navigation

        async def slow(goal: NavigationGoal, hooks: RunObserver | None = None) -> UUID:
            """Держит построение маршрута, пока тест не отпустит первый запрос."""
            started.set()
            await release.wait()
            return await original(goal, hooks)

        stack.navigation.start_navigation = slow  # type: ignore[method-assign]
        first = asyncio.create_task(
            stack.application.open_navigation(waypoint_id="base", pose=None)
        )
        await started.wait()
        with pytest.raises(DomainError, match="TASK_CONFLICT"):
            await stack.application.open_navigation(waypoint_id="near_base", pose=None)
        assert len(stack.application.tasks) == 1
        release.set()
        task, _command_id = await first
        assert stack.application.tasks == [task]
        drive = stack.application.drive
        assert drive is not None
        if not drive.done():
            drive.cancel()
            with suppress(asyncio.CancelledError):
                await drive

    asyncio.run(run())


def test_failed_route_does_not_leave_the_robot_busy() -> None:
    """Срыв построения завершает уже занятую задачу."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()

        async def broken(
            goal: NavigationGoal, hooks: RunObserver | None = None
        ) -> UUID:
            """Маршрут не построен."""
            del goal, hooks
            raise DomainError("нет пути")

        stack.navigation.start_navigation = broken  # type: ignore[method-assign]
        with pytest.raises(DomainError, match="нет пути"):
            await stack.application.open_navigation(waypoint_id="base", pose=None)
        task = stack.application.task
        assert task is not None
        assert task.status is TaskStatus.FAILED
        assert stack.application._busy() is False

    asyncio.run(run())


def test_second_action_does_not_replace_the_running_task() -> None:
    """Второй ACTION при занятом движении получает TASK_CONFLICT и не создаёт задачу."""
    stack = build_manual_stack(ROOT, mode="manual")
    running = Task(
        description="already running",
        created_at=datetime.now(UTC),
        status=TaskStatus.RUNNING,
        steps=[StepRecord(skill="return_to_base")],
    )
    stack.application.task = running
    stack.application.tasks.append(running)
    assert stack.application.motion_conflict(_PLAN) == "TASK_CONFLICT"

    async def run() -> None:
        with pytest.raises(DomainError, match="TASK_CONFLICT"):
            await stack.application.submit_command(_PLAN)

    asyncio.run(run())
    assert stack.application.task is running
    assert stack.application.tasks == [running]


def test_unconfirmed_stop_fails_navigation() -> None:
    """Нет подтверждения остановки — навигация FAILED с STOP_UNCONFIRMED."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        base = stack.world.waypoint(stack.world.base_waypoint_id)
        robot = _UnconfirmedRobot(base.x, base.y)
        navigation = NavigationService(
            stack.world,
            load_navigation_config(ROOT / "configs" / "navigation.yaml"),
            load_simulator_config(ROOT / "configs" / "simulator.yaml"),
            robot,
            robot,
            robot,
            stack.safety,
        )
        result = await navigation.go_to_waypoint("eastern_entrance", _CancelNow())
        assert result.status is NavigationStatus.FAILED
        assert result.error_code == "STOP_UNCONFIRMED"
        assert not stack.safety.latched

    asyncio.run(run())


class _CancelNow:
    """Наблюдатель, который отменяет навигацию на первом tick."""

    def on_tick(self) -> None:
        """Ничего не записывает: отмена уже запрошена."""

    def should_cancel(self) -> bool:
        """Всегда просит остановиться."""
        return True

    def on_visit(self, waypoint_id: str) -> None:
        """Посещений в этом двойнике нет."""


class _UnconfirmedRobot:
    """Порт, чья остановка никогда не подтверждается."""

    def __init__(self, x: float, y: float) -> None:
        """Готовит неподвижную позу в переданной базе мира."""
        self._pose = Pose(x=x, y=y, theta=0.0)

    async def connect(self) -> None:
        """Подключение двойнику не нужно."""

    async def disconnect(self) -> None:
        """Отключение двойнику не нужно."""

    async def get_state(self) -> RobotState:
        """Возвращает робота в базе с нулевой скоростью."""
        return RobotState(
            robot_id="inspection_robot_01",
            pose=self._pose,
            velocity=VelocityCommand(linear=0.0, angular=0.0),
            connected=True,
            motion_state=MotionState.IDLE,
            emergency_stopped=False,
            safety_reason=None,
            active_task_id=None,
            active_command_id=None,
            battery_percent=100,
            simulation_timestamp=0.0,
            wall_timestamp=datetime.now(UTC),
        )

    async def set_velocity(self, command: VelocityCommand, command_id: UUID) -> None:
        """Скорость двойник не применяет."""

    async def stop(self) -> StopResult:
        """Сообщает, что остановка не подтверждена."""
        return StopResult(
            stop_requested=True,
            stop_confirmed=False,
            emergency_latched=False,
            simulation_timestamp=0.0,
            error_code="STOP_UNCONFIRMED",
        )

    async def get_sensor_data(self, sensor_id: str) -> LiDARReading:
        """Возвращает исправный LiDAR, если до датчика дойдёт вызов."""
        return _reading(TelemetryStatus.OK, 0.0)

    def grant(self, command_id: UUID) -> None:
        """Право движения двойнику не нужно."""

    def step(self) -> None:
        """Время двойника не двигается."""

    async def pace(self) -> None:
        """Режим часов двойнику не нужен."""
