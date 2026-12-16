"""Пробелы среза: неизвестная точка, столкновение, пауза, отказ и журнал."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from robot_platform.application.fixed_plan import (
    parse_fixed_plan,
    validate_fixed_plan,
)
from robot_platform.composition import build_manual_stack
from robot_platform.domain.errors import DomainError
from robot_platform.domain.events import PlatformEvent
from robot_platform.domain.geometry import Pose, VelocityCommand
from robot_platform.domain.navigation import NavigationStatus
from robot_platform.domain.robot import MotionState
from robot_platform.domain.task import StepRecord, StepStatus, Task, TaskStatus
from robot_platform.navigation.controller import PathController
from robot_platform.navigation.grid import OccupancyGrid
from robot_platform.safety.guard import SafetyError
from robot_platform.skills.registry import skill_registry

ROOT = Path(__file__).resolve().parents[2]

_RETURN = {
    "intent": "ACTION",
    "actions": [
        {"skill": "navigate_to_waypoint", "parameters": {"waypoint_id": "no_such"}},
        {"skill": "return_to_base", "parameters": {}},
    ],
    "clarification_question": None,
}

_INTO_WALL = {
    "intent": "ACTION",
    "actions": [
        {
            "skill": "navigate_to_waypoint",
            "parameters": {"waypoint_id": "eastern_entrance"},
        },
        {"skill": "return_to_base", "parameters": {}},
    ],
    "clarification_question": None,
}


def test_registry_lists_the_slice_skills() -> None:
    """В реестре skills этого среза, включая прогрев модели."""
    assert set(skill_registry()) == {
        "get_robot_state",
        "get_battery_status",
        "navigate_to_waypoint",
        "inspect_area",
        "return_to_base",
        "stop_robot",
        "get_task_status",
        "cancel_current_task",
        "warm_up",
        "repeat",
        "unlock",
    }


def test_guard_does_not_depend_on_the_simulator_class() -> None:
    """Safety работает через порт: класс Simulator в guard не упоминается."""
    source = (ROOT / "src" / "robot_platform" / "safety" / "guard.py").read_text(
        encoding="utf-8"
    )
    assert "Simulator" not in source


def test_clarification_returns_the_question_without_a_task() -> None:
    """CLARIFICATION не создаёт задачу и отдаёт вопрос в своём поле."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        accepted = await stack.application.open_command(
            {
                "intent": "CLARIFICATION",
                "actions": [],
                "clarification_question": "куда ехать?",
            },
            description="уточнение",
        )
        assert accepted.task is None
        assert accepted.clarification_question == "куда ехать?"
        assert accepted.response == "Clarifying question."
        assert stack.application.tasks == []

    asyncio.run(run())


def test_initialize_does_not_start_a_task() -> None:
    """INITIALIZE не создаёт задачу, не ставит latch и отвечает фразой прогрева."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        accepted = await stack.application.open_command(
            {
                "intent": "INITIALIZE",
                "actions": [{"skill": "warm_up", "parameters": {}}],
                "clarification_question": None,
            },
            description="Warm up",
        )
        assert accepted.task is None
        assert accepted.response == "Warming up the model."
        assert stack.application.tasks == []
        assert stack.safety.latched is False

    asyncio.run(run())


def test_unknown_is_a_validation_error() -> None:
    """UNKNOWN не исполняется: это ошибка валидации, а не успешный план."""
    stack = build_manual_stack(ROOT, mode="manual")
    plan = parse_fixed_plan(
        {"intent": "UNKNOWN", "actions": [], "clarification_question": None}
    )
    with pytest.raises(DomainError, match="UNKNOWN cannot be interpreted"):
        validate_fixed_plan(plan, stack.world)


def test_explicit_stop_latches_without_a_task() -> None:
    """Явный STOP ставит latch и задачу движения не создаёт."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        task = await stack.application.submit_command(
            {"intent": "STOP", "actions": [], "clarification_question": None}
        )
        assert task is None
        accepted = await stack.application.open_command(
            {"intent": "STOP", "actions": [], "clarification_question": None},
            description="стоп",
        )
        assert accepted.task is None
        assert accepted.response == "Immediate stop."
        assert stack.application.tasks == []
        assert stack.safety.latched
        state = await stack.adapter.get_state()
        assert state.velocity.linear == 0.0

    asyncio.run(run())


def test_stop_robot_with_action_intent_is_rejected() -> None:
    """stop_robot при ACTION не исполняется и задачу не создаёт."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        with pytest.raises(
            DomainError, match="stop_robot must be the only action in a STOP plan"
        ):
            await stack.application.open_command(
                {
                    "intent": "ACTION",
                    "actions": [{"skill": "stop_robot", "parameters": {}}],
                    "clarification_question": None,
                },
                description="остановись",
            )
        assert stack.application.tasks == []
        assert stack.safety.latched is False

    asyncio.run(run())


def test_unknown_waypoint_stops_the_task() -> None:
    """Прямой проезд к чужой точке даёт UNKNOWN_WAYPOINT. План с ней задачу не создаёт."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        direct = await stack.navigation.go_to_waypoint("no_such")
        assert direct.status is NavigationStatus.FAILED
        assert direct.error_code == "UNKNOWN_WAYPOINT"
        task = await stack.application.submit_command(_RETURN)
        assert task is None
        assert stack.application.tasks == []
        assert stack.simulator.simulation_time == 0.0

    asyncio.run(run())


def test_next_navigation_forgets_a_finished_command() -> None:
    """Повторный wait последней команды ещё видит отказ. Следующая команда стирает id."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        rejected = await stack.navigation.go_to_waypoint("no_such")
        again = await stack.navigation.wait_navigation_result(rejected.command_id)
        assert again.status is NavigationStatus.FAILED
        assert again.error_code == "UNKNOWN_WAYPOINT"
        command_id = await stack.navigation.start_to_waypoint("eastern_entrance")
        with pytest.raises(DomainError, match="неизвестная команда навигации"):
            await stack.navigation.get_navigation_status(rejected.command_id)
        status = await stack.navigation.get_navigation_status(command_id)
        assert status.status is NavigationStatus.ACTIVE
        assert stack.simulator.simulation_time == 0.0

    asyncio.run(run())


def test_task_journal_keeps_the_current_task_and_a_terminal_tail() -> None:
    """В журнале не больше 32 терминальных задач, текущая из хвоста не выпадает."""
    stack = build_manual_stack(ROOT, mode="manual")
    now = datetime.now(UTC)
    finished: list[Task] = []
    for index in range(32):
        task = Task(
            description=str(index),
            created_at=now,
            steps=[StepRecord(skill="get_robot_state")],
        )
        stack.application.bind_new_task(task)
        task.mark(TaskStatus.RUNNING, now=now)
        task.mark(TaskStatus.COMPLETED, now=now)
        finished.append(task)
    current = Task(
        description="current",
        created_at=now,
        steps=[StepRecord(skill="get_robot_state")],
    )
    current.mark(TaskStatus.RUNNING, now=now)
    current.mark(TaskStatus.COMPLETED, now=now)
    stack.application.bind_new_task(current)
    assert stack.application.task is current
    assert current in stack.application.tasks
    assert finished[0] not in stack.application.tasks
    assert stack.application.get_task(current.task_id) is current
    assert stack.application.get_task(finished[0].task_id) is None
    terminal = [
        item
        for item in stack.application.tasks
        if item.status
        in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
    ]
    assert len(terminal) == 32
    assert len(stack.application.tasks) == 32


def test_blocked_cell_on_the_route_is_a_path_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Клетка в запасе корпуса даёт ошибку пути, а не пустой список."""

    def blocked(
        self: OccupancyGrid, start: tuple[int, int], goal: tuple[int, int]
    ) -> list[tuple[int, int]]:
        """Возвращает маршрут, который задевает занятую клетку границы."""
        del self, goal
        return [start, (0, 0)]

    monkeypatch.setattr(OccupancyGrid, "plan", blocked)

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        result = await stack.navigation.go_to_waypoint("eastern_entrance")
        assert result.status is NavigationStatus.FAILED
        assert result.error_code == "NO_PATH"
        assert stack.simulator.simulation_time == 0.0

    asyncio.run(run())


def test_collision_fails_navigation_and_keeps_the_partial_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Столкновение оставляет последнюю свободную позу и пропускает хвост плана."""

    def drive(self: PathController, pose: Pose) -> VelocityCommand:
        """Всегда командует вперёд, чтобы корпус дошёл до препятствия."""
        del self, pose
        return VelocityCommand(linear=0.8, angular=0.0)

    monkeypatch.setattr(PathController, "command", drive)

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        stack.simulator.pose = Pose(x=9.0, y=10.0, theta=0.0)
        task = await stack.application.submit_command(_INTO_WALL)
        assert task is not None
        assert task.status is TaskStatus.FAILED
        assert task.error == "COLLISION"
        assert task.steps[0].status is StepStatus.FAILED
        assert task.steps[1].status is StepStatus.SKIPPED
        assert task.result is not None
        state = await stack.adapter.get_state()
        assert state.pose.x + stack.simulator.config.robot_radius_m <= 10.0 + 1e-9
        assert state.velocity.linear == 0.0
        assert state.velocity.angular == 0.0
        assert state.safety_reason == "collision"
        assert any(event.name == "collision" for event in stack.bus.snapshot())

    asyncio.run(run())


def test_disconnect_freezes_pose_of_the_old_command() -> None:
    """Разрыв связи обнуляет скорость, следующий tick позу не меняет."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        command_id = uuid4()
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        stack.adapter.step()
        state = await stack.adapter.get_state()
        await stack.adapter.disconnect()
        stack.adapter.step()
        frozen = await stack.adapter.get_state()
        assert frozen.pose.x == pytest.approx(state.pose.x)
        assert frozen.pose.y == pytest.approx(state.pose.y)
        assert frozen.pose.theta == pytest.approx(state.pose.theta)
        assert frozen.velocity.linear == 0.0
        assert frozen.motion_state is MotionState.DISCONNECTED

    asyncio.run(run())


def test_pause_does_not_complete_the_task_and_old_lease_stays_dead() -> None:
    """Пауза не закрывает задачу. Старый command_id после resume скорость не поднимает."""
    stack = build_manual_stack(ROOT, mode="manual")
    running = Task(
        description="paused",
        created_at=datetime.now(UTC),
        status=TaskStatus.RUNNING,
        steps=[StepRecord(skill="return_to_base")],
    )
    stack.application.task = running
    stack.application.tasks.append(running)

    async def run() -> None:
        await stack.adapter.connect()
        command_id = uuid4()
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        stack.adapter.step()
        state = await stack.adapter.get_state()
        stamp = stack.simulator.simulation_time
        stack.adapter.pause()
        stack.adapter.step()
        paused = await stack.adapter.get_state()
        assert paused.pose.x == pytest.approx(state.pose.x)
        assert paused.pose.y == pytest.approx(state.pose.y)
        assert stack.simulator.simulation_time == pytest.approx(stamp)
        assert running.status is TaskStatus.RUNNING
        stack.adapter.resume()
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        stack.adapter.step()
        resumed = await stack.adapter.get_state()
        assert resumed.velocity.linear == 0.0
        assert resumed.pose.x == pytest.approx(state.pose.x)
        assert running.status is not TaskStatus.COMPLETED
        fresh = uuid4()
        stack.adapter.grant(fresh)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), fresh
        )
        stack.adapter.step()
        moving = await stack.adapter.get_state()
        assert moving.velocity.linear == pytest.approx(0.8)

    asyncio.run(run())


def test_battery_low_warns_once_and_motion_continues() -> None:
    """BatteryLow один раз при 20 процентах и ход не запрещает."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        stack.simulator.battery_percent = 20
        await stack.adapter.connect()
        stack.adapter.step()
        stack.adapter.step()
        warnings = [
            event for event in stack.bus.snapshot() if event.name == "BatteryLow"
        ]
        assert len(warnings) == 1
        command_id = uuid4()
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        before = stack.simulator.pose.x
        stack.adapter.step()
        assert stack.simulator.pose.x > before
        assert not stack.safety.latched

    asyncio.run(run())


def test_sensor_recovery_keeps_the_latch() -> None:
    """Снятие отказа даёт новое измерение и SensorRecovered, latch остаётся."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        stack.adapter.set_sensor_fault("lidar", "sensor_failure", True)
        assert stack.simulator.active_faults() == (("lidar", "sensor_failure"),)
        assert stack.simulator.lidar().ranges is None
        stack.adapter.step()
        assert stack.safety.latched
        stack.adapter.set_sensor_fault("lidar", "sensor_failure", False)
        assert stack.simulator.active_faults() == ()
        assert stack.simulator.lidar().ranges is not None
        assert stack.safety.latched
        assert any(event.name == "SensorRecovered" for event in stack.bus.snapshot())

    asyncio.run(run())


def test_reset_refuses_while_the_body_is_inside_an_obstacle() -> None:
    """Reset не проходит, если корпус всё ещё в препятствии."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        stack.simulator.pose = Pose(x=12.0, y=10.0, theta=0.0)
        with pytest.raises(SafetyError, match="препятствии"):
            stack.application.reset()
        assert stack.application.tasks == []

    asyncio.run(run())


def test_reset_refuses_nonzero_speed() -> None:
    """Ненулевая скорость не даёт снять блокировку."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        stack.safety.engage("emergency_stop")
        stack.simulator.emergency_stopped = False
        stack.simulator.velocity = VelocityCommand(linear=0.2, angular=0.0)
        with pytest.raises(SafetyError, match="скорость"):
            stack.application.reset()

    asyncio.run(run())


def test_stop_zeros_speed_when_the_event_queue_is_full() -> None:
    """Переполненная очередь уведомлений не мешает STOP обнулить скорость."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        command_id = uuid4()
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        stack.adapter.step()
        assert stack.simulator.velocity.linear == pytest.approx(0.8)
        while len(stack.bus) < stack.bus.max_size:
            stack.bus.publish(
                PlatformEvent(
                    event_id=uuid4(),
                    name="notice",
                    wall_timestamp=datetime.now(UTC),
                )
            )
        await stack.application.emergency_stop()
        assert stack.bus.dropped >= 1
        assert stack.simulator.velocity.linear == 0.0
        assert stack.safety.latched

    asyncio.run(run())


def test_clearance_stops_before_the_body_enters() -> None:
    """Ближайший tick с запасом 0,10 м останавливает корпус до препятствия."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        stack.simulator.pose = Pose(x=9.7, y=10.0, theta=0.0)
        command_id = uuid4()
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        assert stack.simulator.clearance_hit(0.10)
        stack.adapter.step()
        assert stack.simulator.pose.x == pytest.approx(9.7)
        assert stack.simulator.velocity.linear == 0.0
        assert stack.safety.latched
        assert stack.simulator.safety_reason == "collision"

    asyncio.run(run())


def test_start_returns_before_arrival_and_a_stale_result_does_not_move() -> None:
    """command_id есть до проезда. Повторный результат старой команды позу не двигает."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        command_id = await stack.navigation.start_to_waypoint("eastern_entrance")
        assert stack.simulator.simulation_time == 0.0
        status = await stack.navigation.get_navigation_status(command_id)
        assert status.status is NavigationStatus.ACTIVE
        assert status.command_id == command_id
        cancelled = await stack.navigation.cancel_navigation(command_id)
        assert cancelled.status is NavigationStatus.CANCELLED
        stamp = stack.simulator.simulation_time
        pose = stack.simulator.pose
        again = await stack.navigation.wait_navigation_result(command_id)
        assert again.status is NavigationStatus.CANCELLED
        assert again.command_id == command_id
        assert stack.simulator.simulation_time == pytest.approx(stamp)
        assert stack.simulator.pose.x == pytest.approx(pose.x)
        assert stack.simulator.pose.y == pytest.approx(pose.y)

    asyncio.run(run())
